import csv
import ipaddress
import json
import queue
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

import tools.network_tools as net_tools
from agent.network_agent import build_network_agent
from experiments.fault_injector import BENCHMARK_SCENARIOS, inject_fault
from experiments.run_benchmarks import build_branch_office_topology
from topologies.multi_router_topo import build_multi_router_network
from experiments.run_benchmarks import build_branch_office_topology, build_three_router_core_topology
WRITE_TOOLS = {
    "set_interface_state",
    "configure_interface_ip",
    "manage_route",
    "manage_firewall_rule",
    "reset_link_qos",
}

STATE = {
    "topology_id": "enterprise",
    "active_fault": "Healthy (F0)",
    "agent_running": False,
    "last_rca": None,
}


def _start_topology(topo_id: str, branch_fault: str = "healthy"):
    if net_tools.NET is not None:
        try:
            net_tools.NET.stop()
        except Exception:
            pass
    if topo_id == "branch":
        net_tools.NET = build_branch_office_topology(branch_fault)
        STATE["topology_id"] = "branch"
    elif topo_id == "core3":
        net_tools.NET = build_three_router_core_topology()
        if branch_fault == "healthy":
            # Restore the deleted route on rtr2 if loading healthy 3-router core
            net_tools.NET["rtr2"].cmd("ip route replace 192.168.30.0/24 via 10.10.2.2")
        STATE["topology_id"] = "core3"
    else:
        net_tools.NET = build_multi_router_network()
        STATE["topology_id"] = "enterprise"

    net_tools.reset_agent_memory()
    STATE["active_fault"] = "Healthy (F0)" if branch_fault == "healthy" else branch_fault


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("\n[+] Initializing Mininet topology for AION-NOC Dashboard...")
    _start_topology("enterprise")
    print("[+] AION-NOC Dashboard ready at: http://127.0.0.1:8000\n")
    yield
    print("\n[*] Shutting down Mininet topology...")
    if net_tools.NET is not None:
        net_tools.NET.stop()


app = FastAPI(title="AION-NOC Autonomous Network Operations Center", lifespan=lifespan)


def get_live_network_snapshot() -> Dict[str, Any]:
    net = net_tools.NET
    if not net:
        return {"nodes": [], "links": [], "anomalies": [], "overall_status": "OFFLINE", "rollback_available": False}

    with net_tools.CMD_LOCK:
        nodes_data = []
        anomalies = []
        peer_map = net_tools._get_peer_map()

        for h in net.hosts:
            role = net_tools._get_node_role(h.name)
            if role == "L2-Switch":
                continue
            intfs = net_tools._parse_node_interfaces(h.name)
            routes_raw = net[h.name].cmd("ip -c=never route show").strip()
            routes_list = [r.strip() for r in routes_raw.splitlines() if r.strip()]
            fw_rules = [r.strip() for r in net[h.name].cmd("iptables -S").splitlines() if r.strip()]
            fw_drops = net_tools._has_firewall_drops(h.name)
            arp_raw = net[h.name].cmd("ip -c=never neigh show").strip()
            arp_list = [a.strip() for a in arp_raw.splitlines() if a.strip()]

            node_status = "healthy"
            node_issues = []

            for i in intfs:
                if i["state"] == "DOWN":
                    node_status = "critical"
                    msg = f"{h.name}:{i['intf']} is administratively DOWN"
                    node_issues.append(msg)
                    anomalies.append({"severity": "critical", "node": h.name, "message": msg})
                elif "LOWERLAYERDOWN" in i["state"]:
                    if node_status != "critical":
                        node_status = "warning"
                    peer = peer_map.get(f"{h.name}:{i['intf']}")
                    peer_str = f"{peer[0]}:{peer[1]}" if peer else "peer"
                    msg = f"{h.name}:{i['intf']} is LOWERLAYERDOWN (peer {peer_str} is DOWN)"
                    node_issues.append(msg)
                    anomalies.append({"severity": "warning", "node": h.name, "message": msg})

                if i.get("qdisc"):
                    if node_status != "critical":
                        node_status = "warning"
                    msg = f"{h.name}:{i['intf']} QoS degraded ({i['qdisc']})"
                    node_issues.append(msg)
                    anomalies.append({"severity": "warning", "node": h.name, "message": msg})

                expected_net = net_tools._infer_expected_subnet(h.name, i["intf"])
                if i["ips"] and expected_net:
                    try:
                        curr_net = ipaddress.ip_interface(i["ips"][0]).network
                        if curr_net != expected_net:
                            node_status = "critical"
                            msg = f"{h.name}:{i['intf']} IP {i['ips'][0]} mismatches LAN subnet {expected_net}"
                            node_issues.append(msg)
                            anomalies.append({"severity": "critical", "node": h.name, "message": msg})
                    except ValueError:
                        pass

            if fw_drops:
                node_status = "critical"
                msg = f"{h.name} has active iptables DROP rule: {fw_drops[0]}"
                node_issues.append(msg)
                anomalies.append({"severity": "critical", "node": h.name, "message": msg})

            if role == "End-Host" and "default" not in routes_raw:
                if node_status != "critical":
                    node_status = "warning"
                msg = f"{h.name} is missing default gateway route"
                node_issues.append(msg)
                anomalies.append({"severity": "warning", "node": h.name, "message": msg})
            elif role == "Router":
                for m_net, nh_ip, owner_r in net_tools._get_missing_router_routes(h.name):
                    if node_status != "critical":
                        node_status = "warning"
                    msg = f"Router {h.name} missing route to {m_net} (via {nh_ip} on {owner_r})"
                    node_issues.append(msg)
                    anomalies.append({"severity": "warning", "node": h.name, "message": msg})

            nodes_data.append({
                "id": h.name,
                "role": role,
                "status": node_status,
                "interfaces": intfs,
                "routes": routes_list,
                "firewall": fw_rules,
                "has_fw_drop": bool(fw_drops),
                "arp": arp_list,
                "issues": node_issues,
            })

        for s in net.switches:
            nodes_data.append({
                "id": s.name,
                "role": "L2-Switch",
                "status": "healthy",
                "interfaces": [],
                "routes": ["L2 MAC Learning Bridge (OVSBridge)"],
                "firewall": [],
                "has_fw_drop": False,
                "arp": [],
                "issues": [],
            })

        intf_lookup = {}
        for nd in nodes_data:
            for i in nd["interfaces"]:
                intf_lookup[f"{nd['id']}:{i['intf']}"] = i

        links_data = []
        for link in net.links:
            n1, i1 = link.intf1.node.name, link.intf1.name.split("@")[0]
            n2, i2 = link.intf2.node.name, link.intf2.name.split("@")[0]
            info1 = intf_lookup.get(f"{n1}:{i1}", {"state": "UP", "qdisc": ""})
            info2 = intf_lookup.get(f"{n2}:{i2}", {"state": "UP", "qdisc": ""})

            link_status = "healthy"
            if info1["state"] == "DOWN" or info2["state"] == "DOWN":
                link_status = "critical"
            elif info1.get("qdisc") or info2.get("qdisc"):
                link_status = "warning"
            elif "LOWERLAYERDOWN" in info1["state"] or "LOWERLAYERDOWN" in info2["state"]:
                link_status = "warning"

            links_data.append({
                "source": n1,
                "source_intf": i1,
                "target": n2,
                "target_intf": i2,
                "status": link_status,
            })

        overall = "HEALTHY"
        if any(a["severity"] == "critical" for a in anomalies):
            overall = "CRITICAL"
        elif anomalies:
            overall = "WARNING"

        return {
            "topology_id": STATE["topology_id"],
            "active_fault": STATE["active_fault"],
            "agent_running": STATE["agent_running"],
            "overall_status": overall,
            "rollback_available": net_tools.MEMORY.last_snapshot is not None,
            "nodes": nodes_data,
            "links": links_data,
            "anomalies": anomalies,
        }


class FaultRequest(BaseModel):
    scenario_id: str


class TopologyRequest(BaseModel):
    topology_id: str


class PromptRequest(BaseModel):
    prompt: str


class ToggleIntfRequest(BaseModel):
    node: str
    interface: str
    state: str


@app.get("/api/state")
def api_get_state():
    return get_live_network_snapshot()


@app.get("/api/benchmarks")
def api_get_benchmarks():
    csv_path = PROJECT_ROOT / "experiments" / "benchmark_results.csv"
    rows = []
    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return {"scenarios": BENCHMARK_SCENARIOS, "results": rows}


@app.post("/api/topology")
def api_switch_topology(req: TopologyRequest):
    if STATE["agent_running"]:
        raise HTTPException(status_code=409, detail="Agent is currently running.")
    _start_topology(req.topology_id)
    return get_live_network_snapshot()


@app.post("/api/fault")
def api_inject_fault(req: FaultRequest):
    if STATE["agent_running"]:
        raise HTTPException(status_code=409, detail="Agent is currently running.")
    sc_id = req.scenario_id.upper().strip()

    if sc_id == "F0":
        _start_topology("enterprise")
        prompt = "Audit this Mininet network. Determine if it is healthy or fix any issues found."
    elif sc_id in ("G1", "G2"):
        branch_mode = "asymmetric_return_route" if sc_id == "G1" else "compound_wan_and_host"
        _start_topology("branch", branch_mode)
        STATE["active_fault"] = f"{sc_id} ({branch_mode})"
        prompt = "Host client1 (172.16.10.10) cannot reach server web1 (172.16.20.10). Diagnose and repair the network."
    elif sc_id == "G3":
        _start_topology("core3", "missing_core_route")
        STATE["active_fault"] = "G3 (3-Router Core: Missing route on rtr2)"
        prompt = "Host clientA (192.168.10.10) cannot reach server srvB (192.168.30.10) across the 3-router core network. Diagnose and repair the network."
    else:
        _start_topology("enterprise")
        desc = inject_fault(net_tools.NET, sc_id)
        net_tools.reset_agent_memory()
        STATE["active_fault"] = desc
        matched = next((s for s in BENCHMARK_SCENARIOS if s["id"] == sc_id), None)
        prompt = matched["prompt"] if matched else "Diagnose and fix the network fault."

    return {"snapshot": get_live_network_snapshot(), "suggested_prompt": prompt}


@app.post("/api/node/interface")
def api_manual_toggle_interface(req: ToggleIntfRequest):
    """Allows the operator to manually toggle an interface UP/DOWN from the Node Drawer."""
    if not net_tools.NET or req.node not in net_tools.NET:
        raise HTTPException(status_code=404, detail="Node not found.")
    with net_tools.CMD_LOCK:
        st = "down" if req.state.lower() == "down" else "up"
        net_tools.NET[req.node].cmd(f"ip link set dev {req.interface} {st}")
    STATE["active_fault"] = f"Manual: {req.node}:{req.interface} set {st.upper()}"
    return get_live_network_snapshot()


@app.post("/api/rollback")
def api_rollback():
    if STATE["agent_running"]:
        raise HTTPException(status_code=409, detail="Agent is currently running.")
    ok, msg = net_tools.restore_last_snapshot()
    return {"ok": ok, "message": msg, "snapshot": get_live_network_snapshot()}


@app.post("/api/ping-audit")
def api_ping_audit():
    net = net_tools.NET
    if not net:
        raise HTTPException(status_code=500, detail="Network not initialized")
    with net_tools.CMD_LOCK:
        hosts = [h for h in net.hosts if net_tools._get_node_role(h.name) == "End-Host"]
        results = []
        if len(hosts) >= 2:
            src = hosts[0]
            for dst in hosts[1:]:
                d_intfs = net_tools._parse_node_interfaces(dst.name)
                dst_ip = d_intfs[0]["ips"][0].split("/")[0] if (d_intfs and d_intfs[0]["ips"]) else dst.IP()
                out = src.cmd(f"ping -c 1 -W 1 {dst_ip}").strip()
                ok = " 0% packet loss" in out
                results.append({"src": src.name, "dst": dst.name, "dst_ip": dst_ip, "passed": ok})
    return {"audit": results, "snapshot": get_live_network_snapshot()}


@app.post("/api/agent/stream")
def api_agent_stream(req: PromptRequest):
    if STATE["agent_running"]:
        raise HTTPException(status_code=409, detail="Agent is already running a task.")

    event_queue: queue.Queue = queue.Queue()

    def worker():
        STATE["agent_running"] = True
        start_ts = time.time()
        turns = 0
        reads = 0
        writes = 0
        trace_steps: List[Dict[str, Any]] = []
        try:
            net_tools.reset_agent_memory()
            agent = build_network_agent(model_name="qwen2.5:7b")
            seen_msg_count = 1

            for step in agent.stream(
                {"messages": [HumanMessage(content=req.prompt)], "verification_attempts": 0},
                config={"recursion_limit": 80},
                stream_mode="values",
            ):
                msgs = step["messages"]
                new_msgs = msgs[seen_msg_count:]
                seen_msg_count = len(msgs)

                for m in new_msgs:
                    msg_type = m.__class__.__name__
                    if getattr(m, "tool_calls", None):
                        for tc in m.tool_calls:
                            turns += 1
                            t_name = tc["name"]
                            is_write = t_name in WRITE_TOOLS
                            if is_write:
                                writes += 1
                            else:
                                reads += 1
                            step_rec = {
                                "turn": turns,
                                "tool": t_name,
                                "category": "WRITE" if is_write else "READ",
                                "args": tc["args"],
                                "elapsed": round(time.time() - start_ts, 2),
                                "output": "",
                            }
                            trace_steps.append(step_rec)
                            event_queue.put({
                                "type": "tool_call",
                                "turn": turns,
                                "tool": t_name,
                                "category": "WRITE" if is_write else "READ",
                                "args": tc["args"],
                                "reads": reads,
                                "writes": writes,
                                "elapsed": step_rec["elapsed"],
                            })
                    elif msg_type == "ToolMessage":
                        if trace_steps:
                            trace_steps[-1]["output"] = m.content
                        event_queue.put({
                            "type": "tool_output",
                            "content": m.content,
                            "snapshot": get_live_network_snapshot(),
                        })
                    elif msg_type == "HumanMessage" and "[AUTOMATED VERIFICATION GATE FAILED]" in m.content:
                        event_queue.put({
                            "type": "verification_gate",
                            "status": "REJECTED",
                            "content": m.content,
                        })
                    elif msg_type == "AIMessage" and m.content and not getattr(m, "tool_calls", None):
                        elapsed_total = round(time.time() - start_ts, 2)
                        STATE["last_rca"] = {
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "scenario": STATE["active_fault"],
                            "prompt": req.prompt,
                            "turns": turns,
                            "reads": reads,
                            "writes": writes,
                            "elapsed": elapsed_total,
                            "steps": trace_steps,
                            "summary": m.content,
                        }
                        event_queue.put({
                            "type": "final_summary",
                            "content": m.content,
                            "turns": turns,
                            "reads": reads,
                            "writes": writes,
                            "elapsed": elapsed_total,
                            "snapshot": get_live_network_snapshot(),
                            "rca": STATE["last_rca"],
                        })
        except Exception as e:
            event_queue.put({"type": "error", "message": str(e)})
        finally:
            STATE["agent_running"] = False
            event_queue.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def event_generator():
        while True:
            item = event_queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AION-NOC // Autonomous LLM Network Operations Center</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
  <style>
    :root[data-theme="dark"] {
      --bg-base: #0b0f17;
      --bg-panel: #111827;
      --bg-elevated: #1a2333;
      --bg-input: #0f1623;
      --border: #1e293b;
      --border-subtle: #172030;
      --text-primary: #f1f5f9;
      --text-secondary: #94a3b8;
      --text-muted: #64748b;
      --accent-green: #10b981;
      --accent-green-bg: rgba(16, 185, 129, 0.12);
      --accent-red: #ef4444;
      --accent-red-bg: rgba(239, 68, 68, 0.12);
      --accent-amber: #f59e0b;
      --accent-amber-bg: rgba(245, 158, 11, 0.12);
      --accent-cyan: #0ea5e9;
      --accent-cyan-bg: rgba(14, 165, 233, 0.12);
      --canvas-grid: rgba(148, 163, 184, 0.06);
      --node-fill: #151e2e;
    }

    :root[data-theme="light"] {
      --bg-base: #f1f5f9;
      --bg-panel: #ffffff;
      --bg-elevated: #f8fafc;
      --bg-input: #f8fafc;
      --border: #cbd5e1;
      --border-subtle: #e2e8f0;
      --text-primary: #0f172a;
      --text-secondary: #475569;
      --text-muted: #64748b;
      --accent-green: #059669;
      --accent-green-bg: rgba(5, 150, 105, 0.1);
      --accent-red: #dc2626;
      --accent-red-bg: rgba(220, 38, 38, 0.1);
      --accent-amber: #d97706;
      --accent-amber-bg: rgba(217, 119, 6, 0.1);
      --accent-cyan: #0284c7;
      --accent-cyan-bg: rgba(2, 132, 199, 0.1);
      --canvas-grid: rgba(15, 23, 42, 0.05);
      --node-fill: #ffffff;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg-base);
      color: var(--text-primary);
      font-size: 13px;
      line-height: 1.45;
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    code, pre, .mono { font-family: 'JetBrains Mono', monospace; }

    .topbar {
      height: 54px;
      background: var(--bg-panel);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 18px;
      flex-shrink: 0;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-mark {
      width: 28px; height: 28px; border-radius: 6px;
      background: var(--accent-cyan-bg); border: 1px solid var(--accent-cyan);
      display: flex; align-items: center; justify-content: center;
      color: var(--accent-cyan); font-weight: 700; font-family: 'JetBrains Mono', monospace; font-size: 12px;
    }
    .brand-title { font-weight: 700; font-size: 14px; }
    .brand-sub { color: var(--text-muted); font-size: 11px; font-family: 'JetBrains Mono', monospace; }
    .topbar-controls { display: flex; align-items: center; gap: 8px; }

    .status-pill {
      display: inline-flex; align-items: center; gap: 7px;
      padding: 5px 11px; border-radius: 999px;
      font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 600;
      border: 1px solid transparent;
    }
    .status-pill.HEALTHY { background: var(--accent-green-bg); color: var(--accent-green); border-color: var(--accent-green); }
    .status-pill.WARNING { background: var(--accent-amber-bg); color: var(--accent-amber); border-color: var(--accent-amber); }
    .status-pill.CRITICAL { background: var(--accent-red-bg); color: var(--accent-red); border-color: var(--accent-red); }
    .status-dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }

    .btn, select {
      background: var(--bg-elevated); color: var(--text-primary);
      border: 1px solid var(--border); padding: 6px 11px; border-radius: 6px;
      font-size: 12px; font-weight: 500; cursor: pointer;
      display: inline-flex; align-items: center; gap: 6px;
    }
    .btn:hover:not(:disabled), select:hover { border-color: var(--accent-cyan); }
    .btn:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-primary { background: var(--accent-cyan); color: #ffffff; border-color: var(--accent-cyan); font-weight: 600; }

    .workspace {
      flex: 1; display: grid; grid-template-columns: 310px 1fr 430px;
      gap: 1px; background: var(--border); overflow: hidden;
    }
    .panel { background: var(--bg-panel); display: flex; flex-direction: column; overflow: hidden; }
    .panel-header {
      padding: 9px 14px; border-bottom: 1px solid var(--border);
      display: flex; align-items: center; justify-content: space-between;
      font-weight: 600; font-size: 11px; text-transform: uppercase;
      letter-spacing: 0.05em; color: var(--text-secondary); background: var(--bg-elevated); flex-shrink: 0;
    }
    .panel-body { padding: 12px; overflow-y: auto; flex: 1; }

    .scenario-grid { display: flex; flex-direction: column; gap: 6px; }
    .scenario-card {
      background: var(--bg-elevated); border: 1px solid var(--border);
      border-radius: 6px; padding: 7px 10px; cursor: pointer; text-align: left;
    }
    .scenario-card:hover { border-color: var(--accent-cyan); }
    .scenario-card.active { border-color: var(--accent-amber); background: var(--accent-amber-bg); }
    .sc-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 2px; }
    .sc-id { font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: 11px; color: var(--accent-cyan); }
    .sc-tag {
      font-size: 10px; font-family: 'JetBrains Mono', monospace; padding: 1px 6px;
      border-radius: 4px; background: var(--bg-panel); color: var(--text-secondary); border: 1px solid var(--border);
    }
    .sc-desc { font-size: 11px; color: var(--text-secondary); }

    .anomaly-list { display: flex; flex-direction: column; gap: 6px; margin-top: 8px; }
    .anomaly-item { padding: 7px 10px; border-radius: 6px; font-size: 11px; font-family: 'JetBrains Mono', monospace; border-left: 3px solid; }
    .anomaly-item.critical { background: var(--accent-red-bg); border-left-color: var(--accent-red); color: var(--accent-red); }
    .anomaly-item.warning { background: var(--accent-amber-bg); border-left-color: var(--accent-amber); color: var(--accent-amber); }
    .anomaly-item.healthy { background: var(--accent-green-bg); border-left-color: var(--accent-green); color: var(--accent-green); }

    .center-tabs { display: flex; gap: 4px; }
    .tab-btn {
      background: transparent; border: 1px solid transparent; color: var(--text-secondary);
      padding: 4px 9px; border-radius: 4px; font-size: 11px; font-weight: 600; cursor: pointer;
    }
    .tab-btn.active { background: var(--accent-cyan-bg); color: var(--accent-cyan); border-color: var(--accent-cyan); }

    .topology-container {
      height: 325px; border-bottom: 1px solid var(--border); position: relative;
      background-image: radial-gradient(var(--canvas-grid) 1px, transparent 1px);
      background-size: 18px 18px; flex-shrink: 0; overflow: hidden;
    }
    svg#topo-svg { width: 100%; height: 100%; display: block; }
    .svg-node { cursor: pointer; }
    .topo-legend {
      position: absolute; bottom: 10px; left: 12px; display: flex; gap: 12px;
      background: var(--bg-panel); border: 1px solid var(--border);
      padding: 5px 10px; border-radius: 6px; font-size: 11px; color: var(--text-secondary);
    }
    .legend-item { display: flex; align-items: center; gap: 5px; }
    .legend-swatch { width: 9px; height: 9px; border-radius: 2px; }

    /* SLIDE-OVER NODE DRAWER */
    .node-drawer {
      position: absolute; top: 0; right: 0; width: 330px; height: 100%;
      background: var(--bg-panel); border-left: 1px solid var(--border);
      padding: 12px; overflow-y: auto; display: none; z-index: 10;
      box-shadow: -6px 0 20px rgba(0,0,0,0.3);
    }
    .node-drawer.open { display: block; }

    table.noc-table { width: 100%; border-collapse: collapse; font-size: 12px; }
    table.noc-table th {
      text-align: left; padding: 7px 10px; font-size: 10.5px; text-transform: uppercase;
      color: var(--text-muted); border-bottom: 1px solid var(--border); background: var(--bg-elevated);
      position: sticky; top: 0;
    }
    table.noc-table td { padding: 7px 10px; border-bottom: 1px solid var(--border-subtle); vertical-align: top; }
    .badge {
      display: inline-block; padding: 2px 6px; border-radius: 4px;
      font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 600;
    }
    .badge.healthy, .badge.PASS, .badge.UP { background: var(--accent-green-bg); color: var(--accent-green); }
    .badge.critical, .badge.FAIL, .badge.DOWN { background: var(--accent-red-bg); color: var(--accent-red); }
    .badge.warning, .badge.WRITE, .badge.LOWERLAYERDOWN { background: var(--accent-amber-bg); color: var(--accent-amber); }
    .badge.info, .badge.READ { background: var(--accent-cyan-bg); color: var(--accent-cyan); }

    .kpi-strip {
      display: grid; grid-template-columns: repeat(4, 1fr);
      border-bottom: 1px solid var(--border); background: var(--bg-elevated); flex-shrink: 0;
    }
    .kpi-box { padding: 8px 10px; border-right: 1px solid var(--border); text-align: center; }
    .kpi-box:last-child { border-right: none; }
    .kpi-val { font-family: 'JetBrains Mono', monospace; font-size: 15px; font-weight: 700; }
    .kpi-lbl { font-size: 10px; text-transform: uppercase; color: var(--text-muted); }

    .trace-feed { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
    .trace-card { background: var(--bg-elevated); border: 1px solid var(--border); border-radius: 6px; padding: 9px 11px; }
    .trace-card.final { border-color: var(--accent-green); background: var(--accent-green-bg); }
    .trace-card.gate { border-color: var(--accent-amber); background: var(--accent-amber-bg); }
    .trace-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 5px; font-family: 'JetBrains Mono', monospace; font-size: 11px; }
    .trace-body { font-family: 'JetBrains Mono', monospace; font-size: 11.5px; color: var(--text-secondary); white-space: pre-wrap; word-break: break-word; max-height: 150px; overflow-y: auto; }

    .prompt-dock {
      padding: 10px 12px; border-top: 1px solid var(--border);
      background: var(--bg-elevated); display: flex; flex-direction: column; gap: 8px; flex-shrink: 0;
    }
    textarea#agent-prompt {
      width: 100%; background: var(--bg-input); color: var(--text-primary);
      border: 1px solid var(--border); border-radius: 6px; padding: 8px 10px;
      font-family: 'Inter', sans-serif; font-size: 12.5px; resize: none; height: 52px;
    }
    .bar-track { width: 100%; background: var(--bg-base); height: 8px; border-radius: 4px; overflow: hidden; display: flex; }
    .bar-fill-read { background: var(--accent-cyan); height: 100%; }
    .bar-fill-write { background: var(--accent-amber); height: 100%; }
  </style>
</head>
<body>

  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">AI</div>
      <div>
        <div class="brand-title">AION-NOC // Autonomous Network Operations Center</div>
        <div class="brand-sub">L2/L3/L4/QoS Mininet Plane • LangGraph Verification Gate • Ollama (qwen2.5:7b)</div>
      </div>
    </div>

    <div class="topbar-controls">
      <div id="global-status-pill" class="status-pill HEALTHY">
        <span class="status-dot"></span>
        <span id="global-status-text">SYSTEM HEALTHY</span>
      </div>

      <select id="topology-select" onchange="switchTopology(this.value)">
        <option value="enterprise">Topology 1: Enterprise Dual-Router (10.0.x.x)</option>
        <option value="branch">Topology 2: Branch Office Unseen (172.16.x.x)</option>
        <option value="core3">Topology 3: 3-Router Core Network (192.168.x.x)</option>
      </select>

      <button class="btn" id="rollback-btn" onclick="rollbackSnapshot()" disabled>Rollback Last AI Change</button>
      <button class="btn" onclick="runQuickPingAudit()">Ping All Hosts</button>
      <button class="btn" onclick="injectScenario('F0')">Reset Clean Network</button>
      <button class="btn" id="theme-toggle-btn" onclick="toggleTheme()">Light Mode</button>
    </div>
  </header>

  <main class="workspace">

    <!-- COLUMN 1: 12-SCENARIO FAULT MATRIX & MANAGEMENT PRESETS -->
    <section class="panel">
      <div class="panel-header">
        <div class="center-tabs">
          <button class="tab-btn active" id="left-tab-faults" onclick="switchLeftTab('faults')">Fault Matrix (12)</button>
          <button class="tab-btn" id="left-tab-mgmt" onclick="switchLeftTab('mgmt')">Management Intents</button>
        </div>
        <span class="mono" id="active-fault-label">F0</span>
      </div>
      <div class="panel-body">
        <div class="scenario-grid" id="scenario-list">
          <div class="scenario-card active" onclick="injectScenario('F0', this)">
            <div class="sc-top"><span class="sc-id">F0 // BASELINE</span><span class="sc-tag">Healthy</span></div>
            <div class="sc-desc">Healthy 2-Router topology. Verifies 0 unnecessary writes.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F1', this)">
            <div class="sc-top"><span class="sc-id">F1 // LAYER 2 LAN</span><span class="sc-tag">h2-eth0 DOWN</span></div>
            <div class="sc-desc">Disables host interface h2-eth0 on LAN 1 switch s1.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F2', this)">
            <div class="sc-top"><span class="sc-id">F2 // WAN TRANSIT</span><span class="sc-tag">r1-eth2 DOWN</span></div>
            <div class="sc-desc">Drops WAN link r1-eth2 (triggers LOWERLAYERDOWN & route flush).</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F3', this)">
            <div class="sc-top"><span class="sc-id">F3 // IP SUBNET DRIFT</span><span class="sc-tag">10.0.99.10/24</span></div>
            <div class="sc-desc">Assigns wrong subnet IP to h1 and flushes default gateway.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F4', this)">
            <div class="sc-top"><span class="sc-id">F4 // GATEWAY LOSS</span><span class="sc-tag">No Default GW</span></div>
            <div class="sc-desc">Deletes default gateway route (10.0.1.1) on host h1.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F5', this)">
            <div class="sc-top"><span class="sc-id">F5 // FORWARD ROUTE</span><span class="sc-tag">r1 Static Route</span></div>
            <div class="sc-desc">Deletes forward static route 10.0.2.0/24 from router r1.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F6', this)">
            <div class="sc-top"><span class="sc-id">F6 // ASYMMETRIC L3</span><span class="sc-tag">r2 Return Route</span></div>
            <div class="sc-desc">Deletes return route 10.0.1.0/24 on router r2 (silent drop).</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F7', this)">
            <div class="sc-top"><span class="sc-id">F7 // COMPOUND FAULT</span><span class="sc-tag">L3 + L2 Cascade</span></div>
            <div class="sc-desc">Deletes route 10.0.2.0/24 on r1 AND sets h3-eth0 DOWN.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F8', this)">
            <div class="sc-top"><span class="sc-id">F8 // L4 FIREWALL ACL</span><span class="sc-tag">iptables DROP</span></div>
            <div class="sc-desc">Blocks forwarded traffic via iptables DROP rule on router r1.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('F9', this)">
            <div class="sc-top"><span class="sc-id">F9 // WAN QOS NETEM</span><span class="sc-tag">350ms + 60% Loss</span></div>
            <div class="sc-desc">Injects severe latency & packet loss via tc netem on r1-eth2.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('G1', this)">
            <div class="sc-top"><span class="sc-id">G1 // UNSEEN TOPO</span><span class="sc-tag">172.16.x.x L3</span></div>
            <div class="sc-desc">Branch topology (client1/web1/gwA/gwB): missing return route.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('G2', this)">
            <div class="sc-top"><span class="sc-id">G2 // UNSEEN COMPOUND</span><span class="sc-tag">172.16.x.x L3+L2</span></div>
            <div class="sc-desc">Branch topology: missing route on gwA AND web1-eth0 DOWN.</div>
          </div>
            <div class="scenario-card" onclick="injectScenario('G3', this)">
            <div class="sc-top"><span class="sc-id">G3 // 3-ROUTER CORE</span><span class="sc-tag">rtr1-rtr2-rtr3</span></div>
            <div class="sc-desc">3-Router multi-hop core: missing route to 192.168.30.0/24 on middle router rtr2.</div>
          </div>
        </div>

        <div class="scenario-grid" id="mgmt-list" style="display: none;">
          <div class="scenario-card" onclick="setMgmtIntent('Audit the entire network topology, inspect router firewall rules on r1 and r2, and confirm 0% packet loss.')">
            <div class="sc-top"><span class="sc-id">M1 // SECURITY & HEALTH AUDIT</span><span class="sc-tag">Proactive</span></div>
            <div class="sc-desc">Audits end-to-end connectivity and verifies no rogue iptables rules exist.</div>
          </div>
          <div class="scenario-card" onclick="setMgmtIntent('Reassign host h2 interface h2-eth0 to IP 10.0.1.55/24, ensure its default gateway via 10.0.1.1 is active, and verify ping from h1 to 10.0.1.55.')">
            <div class="sc-top"><span class="sc-id">M2 // HOST IP MIGRATION</span><span class="sc-tag">IPAM Change</span></div>
            <div class="sc-desc">Migrates h2 to 10.0.1.55/24, reconciles default route, and verifies reachability.</div>
          </div>
          <div class="scenario-card" onclick="setMgmtIntent('Inspect Link QoS queuing disciplines (tc qdisc) on both routers r1 and r2 and verify WAN latency between h1 and 10.0.2.10 is below 10ms.')">
            <div class="sc-top"><span class="sc-id">M3 // WAN SLA & QOS AUDIT</span><span class="sc-tag">SLA Check</span></div>
            <div class="sc-desc">Inspects Linux tc qdisc shapers on WAN routers and verifies SLA latency.</div>
          </div>
        </div>

        <div style="margin-top: 14px; font-weight: 600; font-size: 11px; text-transform: uppercase; color: var(--text-secondary);">
          Live Kernel Telemetry Alerts
        </div>
        <div class="anomaly-list" id="anomaly-container"></div>
      </div>
    </section>

    <!-- COLUMN 2: INTERACTIVE TOPOLOGY MAP + CLICKABLE NODE DRAWER + TABLES -->
    <section class="panel">
      <div class="panel-header">
        <span>Live Network Topology (Click Any Node to Inspect / Control)</span>
        <div class="center-tabs">
          <button class="tab-btn active" id="tab-btn-inspector" onclick="switchCenterTab('inspector')">Live Node Inspector</button>
          <button class="tab-btn" id="tab-btn-benchmarks" onclick="switchCenterTab('benchmarks')">Thesis Benchmark Suite (12/12)</button>
        </div>
      </div>

      <div class="topology-container">
        <svg id="topo-svg" viewBox="0 0 780 310"></svg>
        <div class="topo-legend">
          <div class="legend-item"><span class="legend-swatch" style="background: var(--accent-green)"></span> UP / Healthy</div>
          <div class="legend-item"><span class="legend-swatch" style="background: var(--accent-amber)"></span> Route / QoS / LowerLayerDown</div>
          <div class="legend-item"><span class="legend-swatch" style="background: var(--accent-red)"></span> Link DOWN / IP Drift / ACL Drop</div>
        </div>

        <!-- CLICKABLE NODE SLIDE-OVER DRAWER -->
        <div class="node-drawer" id="node-drawer">
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
            <strong class="mono" id="drawer-title" style="font-size:14px;">Node Details</strong>
            <button class="btn" onclick="closeNodeDrawer()" style="padding:2px 8px;">✕</button>
          </div>
          <div id="drawer-content"></div>
        </div>
      </div>

      <div class="panel-body" id="view-inspector" style="padding: 0;">
        <table class="noc-table">
          <thead>
            <tr>
              <th style="width: 85px;">Node</th>
              <th style="width: 90px;">Role</th>
              <th style="width: 85px;">Status</th>
              <th>Interfaces (L2 State, IPv4 CIDR & QoS)</th>
              <th>Kernel Routing Table & L4 Firewall</th>
            </tr>
          </thead>
          <tbody id="node-table-body"></tbody>
        </table>
      </div>

      <div class="panel-body" id="view-benchmarks" style="padding: 0; display: none;">
        <table class="noc-table">
          <thead>
            <tr>
              <th>Scenario</th>
              <th>Status</th>
              <th>Turns</th>
              <th>Reads</th>
              <th>Writes</th>
              <th>Read / Write Ratio</th>
              <th>MTTR (s)</th>
              <th>Fault Description</th>
            </tr>
          </thead>
          <tbody id="benchmark-table-body"></tbody>
        </table>
      </div>
    </section>

    <!-- COLUMN 3: AI AGENT EXECUTION STREAM & RCA REPORT EXPORT -->
    <section class="panel">
      <div class="panel-header">
        <span>Autonomous LangGraph Agent Telemetry</span>
        <div style="display:flex; gap:6px; align-items:center;">
          <button class="btn" id="export-rca-btn" onclick="exportRCAReport()" disabled style="padding:3px 8px; font-size:10.5px;">Export RCA .md</button>
          <span class="badge info" id="agent-run-badge">IDLE</span>
        </div>
      </div>

      <div class="kpi-strip">
        <div class="kpi-box"><div class="kpi-val" id="kpi-turns">0</div><div class="kpi-lbl">Turns</div></div>
        <div class="kpi-box"><div class="kpi-val" id="kpi-reads" style="color: var(--accent-cyan);">0</div><div class="kpi-lbl">Reads</div></div>
        <div class="kpi-box"><div class="kpi-val" id="kpi-writes" style="color: var(--accent-amber);">0</div><div class="kpi-lbl">Writes</div></div>
        <div class="kpi-box"><div class="kpi-val" id="kpi-time">0.0s</div><div class="kpi-lbl">Elapsed</div></div>
      </div>

      <div class="trace-feed" id="trace-feed">
        <div class="trace-card">
          <div class="trace-head">
            <span class="badge info">READY</span>
            <span>Closed-Loop ReAct + Verification Gate</span>
          </div>
          <div class="trace-body">Select any fault scenario (F1–F9 or G1–G2) on the left—or click any node on the topology map to manually toggle interfaces—then click "Run Autonomous AI Remediation".</div>
        </div>
      </div>

      <div class="prompt-dock">
        <textarea id="agent-prompt">Audit this Mininet network. Determine if it is healthy or fix any issues found.</textarea>
        <div style="display: flex; justify-content: space-between; align-items: center;">
          <span class="mono" style="font-size: 11px; color: var(--text-muted);">Model: qwen2.5:7b (temp=0.0)</span>
          <div style="display: flex; gap: 6px;">
            <button class="btn" onclick="clearTraceFeed()">Clear Log</button>
            <button class="btn btn-primary" id="run-agent-btn" onclick="startAgentStream()">Run Autonomous AI Remediation</button>
          </div>
        </div>
      </div>
    </section>

  </main>

  <script>
    let currentSnapshot = null;
    let lastRCAData = null;
    let selectedDrawerNode = null;

    function initTheme() {
      const saved = localStorage.getItem('aion_noc_theme') || 'dark';
      document.documentElement.setAttribute('data-theme', saved);
      document.getElementById('theme-toggle-btn').textContent = saved === 'dark' ? 'Light Mode' : 'Dark Mode';
    }
    function toggleTheme() {
      const current = document.documentElement.getAttribute('data-theme');
      const next = current === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      localStorage.setItem('aion_noc_theme', next);
      document.getElementById('theme-toggle-btn').textContent = next === 'dark' ? 'Light Mode' : 'Dark Mode';
      if (currentSnapshot) renderTopologySVG(currentSnapshot);
    }

    function switchLeftTab(tab) {
      document.getElementById('scenario-list').style.display = tab === 'faults' ? 'flex' : 'none';
      document.getElementById('mgmt-list').style.display = tab === 'mgmt' ? 'flex' : 'none';
      document.getElementById('left-tab-faults').classList.toggle('active', tab === 'faults');
      document.getElementById('left-tab-mgmt').classList.toggle('active', tab === 'mgmt');
    }

    function setMgmtIntent(promptText) {
      document.getElementById('agent-prompt').value = promptText;
    }

    function switchCenterTab(tab) {
      document.getElementById('view-inspector').style.display = tab === 'inspector' ? 'block' : 'none';
      document.getElementById('view-benchmarks').style.display = tab === 'benchmarks' ? 'block' : 'none';
      document.getElementById('tab-btn-inspector').classList.toggle('active', tab === 'inspector');
      document.getElementById('tab-btn-benchmarks').classList.toggle('active', tab === 'benchmarks');
      if (tab === 'benchmarks') loadBenchmarkResults();
    }

    async function refreshState() {
      const res = await fetch('/api/state');
      const snap = await res.json();
      updateUIWithSnapshot(snap);
    }

    function updateUIWithSnapshot(snap) {
      currentSnapshot = snap;

      const pill = document.getElementById('global-status-pill');
      const text = document.getElementById('global-status-text');
      pill.className = 'status-pill ' + snap.overall_status;
      text.textContent = snap.overall_status === 'HEALTHY'
        ? 'NETWORK HEALTHY (0 ANOMALIES)'
        : `${snap.overall_status} // ${snap.anomalies.length} ANOMALY DETECTED`;

      document.getElementById('active-fault-label').textContent = snap.active_fault.split(':')[0];
      document.getElementById('topology-select').value = snap.topology_id;
      document.getElementById('rollback-btn').disabled = !snap.rollback_available;

      const anomBox = document.getElementById('anomaly-container');
      if (snap.anomalies.length === 0) {
        anomBox.innerHTML = `<div class="anomaly-item healthy">All interfaces UP, QoS clean, and routing tables complete.</div>`;
      } else {
        anomBox.innerHTML = snap.anomalies.map(a =>
          `<div class="anomaly-item ${a.severity}">[${a.node.toUpperCase()}] ${a.message}</div>`
        ).join('');
      }

      const tbody = document.getElementById('node-table-body');
      tbody.innerHTML = snap.nodes.map(n => {
        const intfHtml = n.interfaces.length
          ? n.interfaces.map(i => {
              const stClass = i.state === 'UP' ? 'UP' : (i.state === 'DOWN' ? 'DOWN' : 'LOWERLAYERDOWN');
              const ips = i.ips.length ? i.ips.join(', ') : 'no-ip';
              const qosBadge = i.qdisc ? ` <span class="badge warning">QoS: ${i.qdisc}</span>` : '';
              return `<div class="mono" style="margin-bottom:3px;"><span class="badge ${stClass}">${i.state}</span> <strong>${i.intf}</strong>: ${ips}${qosBadge}</div>`;
            }).join('')
          : `<span class="mono" style="color:var(--text-muted)">L2 Switch Ports</span>`;

        const fwBadge = n.has_fw_drop ? `<div style="margin-bottom:4px;"><span class="badge critical">IPTABLES DROP ACTIVE</span></div>` : '';
        const routeHtml = n.routes.length
          ? fwBadge + n.routes.map(r => `<div class="mono" style="font-size:11px; color:var(--text-secondary);">${r}</div>`).join('')
          : fwBadge + `<span class="mono" style="color:var(--accent-red)">(empty routing table)</span>`;

        return `<tr onclick="openNodeDrawer('${n.id}')" style="cursor:pointer;">
          <td class="mono" style="font-weight:700; color:var(--accent-cyan);">${n.id}</td>
          <td><span class="badge info">${n.role}</span></td>
          <td><span class="badge ${n.status}">${n.status.toUpperCase()}</span></td>
          <td>${intfHtml}</td>
          <td>${routeHtml}</td>
        </tr>`;
      }).join('');

      renderTopologySVG(snap);
      if (selectedDrawerNode) renderDrawerContent(selectedDrawerNode);
    }

    function renderTopologySVG(snap) {
      const svg = document.getElementById('topo-svg');
      const isBranch = snap.topology_id === 'branch';

      const coords = snap.topology_id === 'branch' ? {
   'client1': { x: 95,  y: 155 },
   's3':      { x: 235, y: 155 },
   'gwA':     { x: 345, y: 155 },
   'gwB':     { x: 455, y: 155 },
   's4':      { x: 565, y: 155 },
   'web1':    { x: 695, y: 155 }
 } : (snap.topology_id === 'core3' ? {
   'clientA': { x: 75,  y: 155 },
   's5':      { x: 185, y: 155 },
   'rtr1':    { x: 290, y: 155 },
   'rtr2':    { x: 400, y: 155 },
   'rtr3':    { x: 510, y: 155 },
   's6':      { x: 615, y: 155 },
   'srvB':    { x: 715, y: 155 }
 } : {
   'h1': { x: 85,  y: 85  },
   'h2': { x: 85,  y: 225 },
   's1': { x: 220, y: 155 },
   'r1': { x: 335, y: 155 },
   'r2': { x: 455, y: 155 },
   's2': { x: 570, y: 155 },
   'h3': { x: 700, y: 85  },
   'h4': { x: 700, y: 225 }
 });

      const style = getComputedStyle(document.documentElement);
      const colGreen = style.getPropertyValue('--accent-green').trim();
      const colRed = style.getPropertyValue('--accent-red').trim();
      const colAmber = style.getPropertyValue('--accent-amber').trim();
      const colBorder = style.getPropertyValue('--border').trim();
      const colText = style.getPropertyValue('--text-primary').trim();
      const colMuted = style.getPropertyValue('--text-secondary').trim();
      const colNodeFill = style.getPropertyValue('--node-fill').trim();

      let html = '';

      for (const l of snap.links) {
        const p1 = coords[l.source];
        const p2 = coords[l.target];
        if (!p1 || !p2) continue;
        let stroke = colGreen;
        let dash = '';
        if (l.status === 'critical') { stroke = colRed; dash = '6,4'; }
        else if (l.status === 'warning') { stroke = colAmber; dash = '4,3'; }

        html += `<line x1="${p1.x}" y1="${p1.y}" x2="${p2.x}" y2="${p2.y}"
                  stroke="${stroke}" stroke-width="2.5" stroke-dasharray="${dash}" opacity="0.85" />`;

        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2 - 7;
        html += `<text x="${mx}" y="${my}" text-anchor="middle" fill="${colMuted}"
                  font-family="JetBrains Mono" font-size="9.5">${l.source_intf} ↔ ${l.target_intf}</text>`;
      }

      for (const n of snap.nodes) {
        const pt = coords[n.id];
        if (!pt) continue;
        let stroke = colGreen;
        if (n.status === 'critical') stroke = colRed;
        else if (n.status === 'warning') stroke = colAmber;
        else if (n.role === 'L2-Switch') stroke = colBorder;

        const ipLabel = (n.interfaces && n.interfaces[0] && n.interfaces[0].ips[0])
          ? n.interfaces[0].ips[0]
          : (n.role === 'L2-Switch' ? 'L2 Bridge' : '');

        html += `<g class="svg-node" onclick="openNodeDrawer('${n.id}')">`;
        if (n.role === 'Router') {
          html += `<circle cx="${pt.x}" cy="${pt.y}" r="24" fill="${colNodeFill}" stroke="${stroke}" stroke-width="2.5"/>`;
        } else if (n.role === 'L2-Switch') {
          html += `<rect x="${pt.x - 22}" y="${pt.y - 16}" width="44" height="32" rx="4" fill="${colNodeFill}" stroke="${stroke}" stroke-width="2"/>`;
        } else {
          html += `<rect x="${pt.x - 26}" y="${pt.y - 20}" width="52" height="40" rx="7" fill="${colNodeFill}" stroke="${stroke}" stroke-width="2.5"/>`;
        }
        if (n.has_fw_drop) {
          html += `<circle cx="${pt.x + 18}" cy="${pt.y - 18}" r="7" fill="${colRed}" />
                   <text x="${pt.x + 18}" y="${pt.y - 15}" text-anchor="middle" fill="#fff" font-size="9" font-weight="700">!</text>`;
        }
        html += `<text x="${pt.x}" y="${pt.y + 4}" text-anchor="middle" fill="${colText}"
                  font-family="JetBrains Mono" font-weight="700" font-size="12">${n.id}</text>`;
        html += `<text x="${pt.x}" y="${pt.y + 38}" text-anchor="middle" fill="${colMuted}"
                  font-family="JetBrains Mono" font-size="10">${ipLabel}</text>`;
        html += `</g>`;
      }

      svg.innerHTML = html;
    }

    function openNodeDrawer(nodeId) {
      selectedDrawerNode = nodeId;
      document.getElementById('node-drawer').classList.add('open');
      renderDrawerContent(nodeId);
    }

    function closeNodeDrawer() {
      selectedDrawerNode = null;
      document.getElementById('node-drawer').classList.remove('open');
    }

    function renderDrawerContent(nodeId) {
      if (!currentSnapshot) return;
      const node = currentSnapshot.nodes.find(n => n.id === nodeId);
      if (!node) return;
      document.getElementById('drawer-title').textContent = `Node: ${node.id} (${node.role})`;

      const intfHtml = node.interfaces.length
        ? node.interfaces.map(i => {
            const nextState = i.state === 'DOWN' ? 'up' : 'down';
            const btnLabel = i.state === 'DOWN' ? 'Set UP' : 'Set DOWN';
            return `<div style="padding:6px; border:1px solid var(--border); border-radius:6px; margin-bottom:6px;">
              <div style="display:flex; justify-content:space-between; align-items:center;">
                <span class="mono"><strong>${i.intf}</strong> <span class="badge ${i.state === 'UP' ? 'UP' : 'DOWN'}">${i.state}</span></span>
                <button class="btn" style="padding:2px 7px; font-size:10.5px;" onclick="toggleNodeIntf('${node.id}', '${i.intf}', '${nextState}')">${btnLabel}</button>
              </div>
              <div class="mono" style="font-size:11px; color:var(--text-secondary); margin-top:4px;">IP: ${i.ips.join(', ') || 'none'}</div>
              ${i.qdisc ? `<div class="mono" style="font-size:10.5px; color:var(--accent-amber);">QoS: ${i.qdisc}</div>` : ''}
            </div>`;
          }).join('')
        : `<div class="mono" style="color:var(--text-muted)">Unmanaged L2 Switch</div>`;

      const routesHtml = node.routes.map(r => `<div class="mono" style="font-size:11px;">${r}</div>`).join('') || '(empty)';
      const fwHtml = node.firewall.map(f => `<div class="mono" style="font-size:10.5px;">${f}</div>`).join('') || '(none)';

      document.getElementById('drawer-content').innerHTML = `
        <div style="font-size:11px; font-weight:600; text-transform:uppercase; color:var(--text-secondary); margin-bottom:6px;">Interfaces & Manual Control</div>
        ${intfHtml}
        <div style="font-size:11px; font-weight:600; text-transform:uppercase; color:var(--text-secondary); margin:10px 0 4px;">Routing Table</div>
        <div style="padding:6px; background:var(--bg-elevated); border-radius:6px;">${routesHtml}</div>
        <div style="font-size:11px; font-weight:600; text-transform:uppercase; color:var(--text-secondary); margin:10px 0 4px;">iptables Firewall Policy</div>
        <div style="padding:6px; background:var(--bg-elevated); border-radius:6px;">${fwHtml}</div>
      `;
    }

    async function toggleNodeIntf(node, intf, state) {
      const res = await fetch('/api/node/interface', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ node, interface: intf, state })
      });
      if (res.ok) {
        const snap = await res.json();
        updateUIWithSnapshot(snap);
      }
    }

    async function rollbackSnapshot() {
      const res = await fetch('/api/rollback', { method: 'POST' });
      const data = await res.json();
      updateUIWithSnapshot(data.snapshot);
      const feed = document.getElementById('trace-feed');
      feed.insertAdjacentHTML('beforeend', `
        <div class="trace-card gate">
          <div class="trace-head"><span class="badge warning">CONFIGURATION ROLLBACK</span><span>State Restored</span></div>
          <div class="trace-body">${data.message}</div>
        </div>
      `);
      feed.scrollTop = feed.scrollHeight;
    }

    function exportRCAReport() {
      if (!lastRCAData) return;
      const r = lastRCAData;
      let md = `# AION-NOC Incident Root Cause Analysis (RCA) Report\n\n`;
      md += `- **Timestamp:** ${r.timestamp}\n`;
      md += `- **Active Scenario:** ${r.scenario}\n`;
      md += `- **Operator Intent:** ${r.prompt}\n`;
      md += `- **Metrics:** ${r.turns} Reasoning Turns (${r.reads} Reads, ${r.writes} Writes) | **MTTR:** ${r.elapsed}s\n\n`;
      md += `## Tool Execution Timeline\n\n`;
      for (const s of r.steps) {
        md += `### Turn ${s.turn} [${s.category}] — \`${s.tool}\` (${s.elapsed}s)\n`;
        md += `- **Arguments:** \`${JSON.stringify(s.args)}\`\n`;
        md += `\`\`\`text\n${s.output}\n\`\`\`\n\n`;
      }
      md += `## Final Agent Resolution Summary\n\n${r.summary}\n`;

      const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `AION_NOC_RCA_Report_${Date.now()}.md`;
      a.click();
    }

    async function injectScenario(scId, cardEl) {
      if (cardEl) {
        document.querySelectorAll('.scenario-card').forEach(c => c.classList.remove('active'));
        cardEl.classList.add('active');
      }
      const res = await fetch('/api/fault', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scenario_id: scId })
      });
      if (!res.ok) return;
      const data = await res.json();
      updateUIWithSnapshot(data.snapshot);
      document.getElementById('agent-prompt').value = data.suggested_prompt;
    }

    async function switchTopology(topoId) {
      const res = await fetch('/api/topology', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topology_id: topoId })
      });
      if (res.ok) {
        const snap = await res.json();
        updateUIWithSnapshot(snap);
      }
    }

    async function runQuickPingAudit() {
      const res = await fetch('/api/ping-audit', { method: 'POST' });
      const data = await res.json();
      updateUIWithSnapshot(data.snapshot);
      const feed = document.getElementById('trace-feed');
      const summary = data.audit.map(a =>
        `${a.src} -> ${a.dst} (${a.dst_ip}): ${a.passed ? '0% LOSS (OK)' : '100% LOSS (FAILED)'}`
      ).join('\n');
      feed.insertAdjacentHTML('beforeend', `
        <div class="trace-card">
          <div class="trace-head"><span class="badge info">PING AUDIT</span><span>End-to-End Host Matrix</span></div>
          <div class="trace-body">${summary}</div>
        </div>
      `);
      feed.scrollTop = feed.scrollHeight;
    }

    function clearTraceFeed() {
      document.getElementById('trace-feed').innerHTML = '';
      document.getElementById('kpi-turns').textContent = '0';
      document.getElementById('kpi-reads').textContent = '0';
      document.getElementById('kpi-writes').textContent = '0';
      document.getElementById('kpi-time').textContent = '0.0s';
    }

    async function startAgentStream() {
      const prompt = document.getElementById('agent-prompt').value.trim();
      if (!prompt) return;

      const btn = document.getElementById('run-agent-btn');
      const badge = document.getElementById('agent-run-badge');
      const feed = document.getElementById('trace-feed');

      btn.disabled = true;
      btn.textContent = 'Agent Executing...';
      badge.className = 'badge warning';
      badge.textContent = 'RUNNING';

      feed.insertAdjacentHTML('beforeend', `
        <div class="trace-card">
          <div class="trace-head"><span class="badge info">OPERATOR INTENT</span><span>Submitted to LangGraph</span></div>
          <div class="trace-body">${prompt}</div>
        </div>
      `);
      feed.scrollTop = feed.scrollHeight;

      try {
        const response = await fetch('/api/agent/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ prompt })
        });

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split('\n\n');
          buffer = parts.pop();

          for (const chunk of parts) {
            if (!chunk.startsWith('data: ')) continue;
            const evt = JSON.parse(chunk.slice(6));

            if (evt.type === 'tool_call') {
              document.getElementById('kpi-turns').textContent = evt.turn;
              document.getElementById('kpi-reads').textContent = evt.reads;
              document.getElementById('kpi-writes').textContent = evt.writes;
              document.getElementById('kpi-time').textContent = evt.elapsed + 's';

              feed.insertAdjacentHTML('beforeend', `
                <div class="trace-card">
                  <div class="trace-head">
                    <span><span class="badge ${evt.category}">${evt.category}</span> Turn ${evt.turn}: <strong>${evt.tool}</strong></span>
                    <span>${evt.elapsed}s</span>
                  </div>
                  <div class="trace-body">Args: ${JSON.stringify(evt.args)}</div>
                </div>
              `);
            } else if (evt.type === 'tool_output') {
              if (evt.snapshot) updateUIWithSnapshot(evt.snapshot);
              const cards = feed.querySelectorAll('.trace-card');
              const lastCard = cards[cards.length - 1];
              if (lastCard) {
                const body = lastCard.querySelector('.trace-body');
                body.textContent += '\n\n' + evt.content;
              }
            } else if (evt.type === 'verification_gate') {
              feed.insertAdjacentHTML('beforeend', `
                <div class="trace-card gate">
                  <div class="trace-head"><span class="badge warning">VERIFICATION GATE</span><span>Premature Stop Prevented</span></div>
                  <div class="trace-body">${evt.content}</div>
                </div>
              `);
            } else if (evt.type === 'final_summary') {
              if (evt.snapshot) updateUIWithSnapshot(evt.snapshot);
              if (evt.rca) {
                lastRCAData = evt.rca;
                document.getElementById('export-rca-btn').disabled = false;
              }
              document.getElementById('kpi-time').textContent = evt.elapsed + 's';
              feed.insertAdjacentHTML('beforeend', `
                <div class="trace-card final">
                  <div class="trace-head"><span class="badge healthy">VERIFIED & COMPLETED</span><span>${evt.turns} Turns • ${evt.elapsed}s</span></div>
                  <div class="trace-body">${evt.content}</div>
                </div>
              `);
            }
            feed.scrollTop = feed.scrollHeight;
          }
        }
      } catch (err) {
        feed.insertAdjacentHTML('beforeend', `<div class="trace-card"><div class="trace-body" style="color:var(--accent-red)">Error: ${err}</div></div>`);
      } finally {
        btn.disabled = false;
        btn.textContent = 'Run Autonomous AI Remediation';
        badge.className = 'badge healthy';
        badge.textContent = 'IDLE';
      }
    }

    async function loadBenchmarkResults() {
      const res = await fetch('/api/benchmarks');
      const data = await res.json();
      const tbody = document.getElementById('benchmark-table-body');
      if (!data.results || data.results.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" class="mono">No benchmark_results.csv found yet.</td></tr>`;
        return;
      }
      tbody.innerHTML = data.results.map(r => {
        const reads = parseInt(r.read || 0);
        const writes = parseInt(r.write || 0);
        const total = Math.max(reads + writes, 1);
        const rPct = Math.round((reads / total) * 100);
        const wPct = 100 - rPct;
        return `<tr>
          <td class="mono" style="font-weight:700;">${r.id}</td>
          <td><span class="badge ${r.status}">${r.status}</span></td>
          <td class="mono">${r.turns}</td>
          <td class="mono" style="color:var(--accent-cyan)">${reads}</td>
          <td class="mono" style="color:var(--accent-amber)">${writes}</td>
          <td style="width:140px; vertical-align:middle;">
            <div class="bar-track">
              <div class="bar-fill-read" style="width:${rPct}%"></div>
              <div class="bar-fill-write" style="width:${wPct}%"></div>
            </div>
          </td>
          <td class="mono">${r.time}s</td>
          <td style="color:var(--text-secondary)">${r.description}</td>
        </tr>`;
      }).join('');
    }

    initTheme();
    refreshState();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def serve_noc_ui():
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")