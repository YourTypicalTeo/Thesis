import csv
import ipaddress
import json
import queue
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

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

WRITE_TOOLS = {"set_interface_state", "configure_interface_ip", "manage_route"}

STATE = {
    "topology_id": "enterprise",  # "enterprise" (10.0.x.x) or "branch" (172.16.x.x)
    "active_fault": "Healthy (F0)",
    "agent_running": False,
    "conversation_history": [],
}


def _start_topology(topo_id: str, branch_fault: str = "healthy"):
    """Safely stops any existing Mininet instance and starts the requested topology."""
    if net_tools.NET is not None:
        try:
            net_tools.NET.stop()
        except Exception:
            pass
    if topo_id == "branch":
        net_tools.NET = build_branch_office_topology(branch_fault)
        STATE["topology_id"] = "branch"
    else:
        net_tools.NET = build_multi_router_network()
        STATE["topology_id"] = "enterprise"

    net_tools.reset_agent_memory()
    STATE["active_fault"] = "Healthy (F0)" if branch_fault == "healthy" else branch_fault
    STATE["conversation_history"] = []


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


# =====================================================================
# LIVE TOPOLOGY & TELEMETRY SNAPSHOT BUILDER
# =====================================================================

def get_live_network_snapshot() -> Dict[str, Any]:
    """Collects live L2/L3 state from Mininet to render the NOC topology and tables."""
    net = net_tools.NET
    if not net:
        return {"nodes": [], "links": [], "anomalies": [], "overall_status": "OFFLINE"}

    with net_tools.CMD_LOCK:
        nodes_data = []
        anomalies = []
        peer_map = net_tools._get_peer_map()

        # 1. Inspect Hosts & Routers
        for h in net.hosts:
            role = net_tools._get_node_role(h.name)
            if role == "L2-Switch":
                continue
            intfs = net_tools._parse_node_interfaces(h.name)
            routes_raw = net[h.name].cmd("ip -c=never route show").strip()
            routes_list = [r.strip() for r in routes_raw.splitlines() if r.strip()]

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

            if role == "End-Host" and "default" not in routes_raw:
                if node_status != "critical":
                    node_status = "warning"
                msg = f"{h.name} is missing default gateway route"
                node_issues.append(msg)
                anomalies.append({"severity": "warning", "node": h.name, "message": msg})
            elif role == "Router":
                missing_routes = net_tools._get_missing_router_routes(h.name)
                for m_net, nh_ip, owner_r in missing_routes:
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
                "issues": node_issues,
            })

        # 2. Add L2 Switches
        for s in net.switches:
            nodes_data.append({
                "id": s.name,
                "role": "L2-Switch",
                "status": "healthy",
                "interfaces": [],
                "routes": ["L2 MAC Learning Bridge (OVSBridge)"],
                "issues": [],
            })

        # 3. Build Links with State
        intf_state_lookup = {}
        for nd in nodes_data:
            for i in nd["interfaces"]:
                intf_state_lookup[f"{nd['id']}:{i['intf']}"] = i["state"]

        links_data = []
        for link in net.links:
            n1, i1 = link.intf1.node.name, link.intf1.name.split("@")[0]
            n2, i2 = link.intf2.node.name, link.intf2.name.split("@")[0]
            s1 = intf_state_lookup.get(f"{n1}:{i1}", "UP")
            s2 = intf_state_lookup.get(f"{n2}:{i2}", "UP")

            link_status = "healthy"
            if s1 == "DOWN" or s2 == "DOWN":
                link_status = "critical"
            elif "LOWERLAYERDOWN" in s1 or "LOWERLAYERDOWN" in s2:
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
            "nodes": nodes_data,
            "links": links_data,
            "anomalies": anomalies,
        }


# =====================================================================
# API ENDPOINTS
# =====================================================================

class FaultRequest(BaseModel):
    scenario_id: str


class TopologyRequest(BaseModel):
    topology_id: str


class PromptRequest(BaseModel):
    prompt: str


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
    else:
        _start_topology("enterprise")
        desc = inject_fault(net_tools.NET, sc_id)
        net_tools.reset_agent_memory()
        STATE["active_fault"] = desc
        matched = next((s for s in BENCHMARK_SCENARIOS if s["id"] == sc_id), None)
        prompt = matched["prompt"] if matched else "Diagnose and fix the network fault."

    return {"snapshot": get_live_network_snapshot(), "suggested_prompt": prompt}


@app.post("/api/ping-audit")
def api_ping_audit():
    """Runs a quick connectivity check across all End-Hosts."""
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
    """Streams live LangGraph turns (tool calls, outputs, verification gate, final answer) via SSE."""
    if STATE["agent_running"]:
        raise HTTPException(status_code=409, detail="Agent is already running a task.")

    event_queue: queue.Queue = queue.Queue()

    def worker():
        STATE["agent_running"] = True
        start_ts = time.time()
        turns = 0
        reads = 0
        writes = 0
        try:
            net_tools.reset_agent_memory()
            agent = build_network_agent(model_name="qwen2.5:7b")
            seen_msg_count = 1  # Skip initial user message

            for step in agent.stream(
                {"messages": [HumanMessage(content=req.prompt)], "verification_attempts": 0},
                config={"recursion_limit": 50},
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
                            event_queue.put({
                                "type": "tool_call",
                                "turn": turns,
                                "tool": t_name,
                                "category": "WRITE" if is_write else "READ",
                                "args": tc["args"],
                                "reads": reads,
                                "writes": writes,
                                "elapsed": round(time.time() - start_ts, 2),
                            })
                    elif msg_type == "ToolMessage":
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
                        event_queue.put({
                            "type": "final_summary",
                            "content": m.content,
                            "turns": turns,
                            "reads": reads,
                            "writes": writes,
                            "elapsed": round(time.time() - start_ts, 2),
                            "snapshot": get_live_network_snapshot(),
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


# =====================================================================
# FRONTEND SINGLE-PAGE APPLICATION (HTML5 / CSS3 / JS)
# =====================================================================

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
      --shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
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
      --shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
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
      transition: background-color 0.15s ease, color 0.15s ease;
    }

    code, pre, .mono {
      font-family: 'JetBrains Mono', monospace;
    }

    /* TOP COMMAND BAR */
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
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
    }
    .brand-mark {
      width: 28px;
      height: 28px;
      border-radius: 6px;
      background: var(--accent-cyan-bg);
      border: 1px solid var(--accent-cyan);
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--accent-cyan);
      font-weight: 700;
      font-family: 'JetBrains Mono', monospace;
      font-size: 12px;
    }
    .brand-title {
      font-weight: 700;
      font-size: 14px;
      letter-spacing: -0.01em;
    }
    .brand-sub {
      color: var(--text-muted);
      font-size: 11px;
      font-family: 'JetBrains Mono', monospace;
    }

    .topbar-controls {
      display: flex;
      align-items: center;
      gap: 10px;
    }

    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      padding: 5px 11px;
      border-radius: 999px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 11px;
      font-weight: 600;
      border: 1px solid transparent;
    }
    .status-pill.HEALTHY {
      background: var(--accent-green-bg);
      color: var(--accent-green);
      border-color: var(--accent-green);
    }
    .status-pill.WARNING {
      background: var(--accent-amber-bg);
      color: var(--accent-amber);
      border-color: var(--accent-amber);
    }
    .status-pill.CRITICAL {
      background: var(--accent-red-bg);
      color: var(--accent-red);
      border-color: var(--accent-red);
    }
    .status-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: currentColor;
    }

    .btn, select {
      background: var(--bg-elevated);
      color: var(--text-primary);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
      transition: border-color 0.15s ease, background 0.15s ease;
    }
    .btn:hover, select:hover {
      border-color: var(--accent-cyan);
    }
    .btn-primary {
      background: var(--accent-cyan);
      color: #ffffff;
      border-color: var(--accent-cyan);
      font-weight: 600;
    }
    .btn-primary:hover {
      opacity: 0.92;
    }

    /* MAIN GRID WORKSPACE */
    .workspace {
      flex: 1;
      display: grid;
      grid-template-columns: 300px 1fr 430px;
      gap: 1px;
      background: var(--border);
      overflow: hidden;
    }

    .panel {
      background: var(--bg-panel);
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }

    .panel-header {
      padding: 10px 14px;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      font-weight: 600;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-secondary);
      background: var(--bg-elevated);
      flex-shrink: 0;
    }

    .panel-body {
      padding: 12px;
      overflow-y: auto;
      flex: 1;
    }

    /* LEFT COLUMN: FAULT INJECTION & ANOMALIES */
    .scenario-grid {
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .scenario-card {
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 10px;
      cursor: pointer;
      text-align: left;
      transition: all 0.12s ease;
    }
    .scenario-card:hover {
      border-color: var(--accent-cyan);
    }
    .scenario-card.active {
      border-color: var(--accent-amber);
      background: var(--accent-amber-bg);
    }
    .sc-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 3px;
    }
    .sc-id {
      font-family: 'JetBrains Mono', monospace;
      font-weight: 700;
      font-size: 11px;
      color: var(--accent-cyan);
    }
    .sc-tag {
      font-size: 10px;
      font-family: 'JetBrains Mono', monospace;
      padding: 1px 6px;
      border-radius: 4px;
      background: var(--bg-panel);
      color: var(--text-secondary);
      border: 1px solid var(--border);
    }
    .sc-desc {
      font-size: 11.5px;
      color: var(--text-secondary);
      line-height: 1.35;
    }

    .anomaly-list {
      display: flex;
      flex-direction: column;
      gap: 6px;
      margin-top: 8px;
    }
    .anomaly-item {
      padding: 8px 10px;
      border-radius: 6px;
      font-size: 11.5px;
      font-family: 'JetBrains Mono', monospace;
      border-left: 3px solid;
    }
    .anomaly-item.critical {
      background: var(--accent-red-bg);
      border-left-color: var(--accent-red);
      color: var(--accent-red);
    }
    .anomaly-item.warning {
      background: var(--accent-amber-bg);
      border-left-color: var(--accent-amber);
      color: var(--accent-amber);
    }
    .anomaly-item.healthy {
      background: var(--accent-green-bg);
      border-left-color: var(--accent-green);
      color: var(--accent-green);
    }

    /* CENTER COLUMN: TOPOLOGY CANVAS & NODE / BENCHMARK TABS */
    .center-tabs {
      display: flex;
      gap: 4px;
    }
    .tab-btn {
      background: transparent;
      border: 1px solid transparent;
      color: var(--text-secondary);
      padding: 4px 10px;
      border-radius: 4px;
      font-size: 11px;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active {
      background: var(--accent-cyan-bg);
      color: var(--accent-cyan);
      border-color: var(--accent-cyan);
    }

    .topology-container {
      height: 330px;
      border-bottom: 1px solid var(--border);
      position: relative;
      background-image: radial-gradient(var(--canvas-grid) 1px, transparent 1px);
      background-size: 18px 18px;
      flex-shrink: 0;
    }
    svg#topo-svg {
      width: 100%;
      height: 100%;
      display: block;
    }
    .topo-legend {
      position: absolute;
      bottom: 10px;
      left: 12px;
      display: flex;
      gap: 12px;
      background: var(--bg-panel);
      border: 1px solid var(--border);
      padding: 5px 10px;
      border-radius: 6px;
      font-size: 11px;
      color: var(--text-secondary);
    }
    .legend-item {
      display: flex;
      align-items: center;
      gap: 5px;
    }
    .legend-swatch {
      width: 9px;
      height: 9px;
      border-radius: 2px;
    }

    /* TABLES */
    table.noc-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }
    table.noc-table th {
      text-align: left;
      padding: 7px 10px;
      font-size: 10.5px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      border-bottom: 1px solid var(--border);
      background: var(--bg-elevated);
      position: sticky;
      top: 0;
    }
    table.noc-table td {
      padding: 7px 10px;
      border-bottom: 1px solid var(--border-subtle);
      vertical-align: top;
    }
    table.noc-table tr:hover td {
      background: var(--bg-elevated);
    }
    .badge {
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 10.5px;
      font-weight: 600;
    }
    .badge.healthy, .badge.PASS, .badge.UP {
      background: var(--accent-green-bg);
      color: var(--accent-green);
    }
    .badge.critical, .badge.FAIL, .badge.DOWN {
      background: var(--accent-red-bg);
      color: var(--accent-red);
    }
    .badge.warning, .badge.WRITE, .badge.LOWERLAYERDOWN {
      background: var(--accent-amber-bg);
      color: var(--accent-amber);
    }
    .badge.info, .badge.READ {
      background: var(--accent-cyan-bg);
      color: var(--accent-cyan);
    }

    /* RIGHT COLUMN: AI AGENT STREAM & COPILOT */
    .kpi-strip {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      border-bottom: 1px solid var(--border);
      background: var(--bg-elevated);
      flex-shrink: 0;
    }
    .kpi-box {
      padding: 8px 10px;
      border-right: 1px solid var(--border);
      text-align: center;
    }
    .kpi-box:last-child { border-right: none; }
    .kpi-val {
      font-family: 'JetBrains Mono', monospace;
      font-size: 15px;
      font-weight: 700;
      color: var(--text-primary);
    }
    .kpi-lbl {
      font-size: 10px;
      text-transform: uppercase;
      color: var(--text-muted);
    }

    .trace-feed {
      flex: 1;
      overflow-y: auto;
      padding: 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .trace-card {
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 9px 11px;
    }
    .trace-card.final {
      border-color: var(--accent-green);
      background: var(--accent-green-bg);
    }
    .trace-card.gate {
      border-color: var(--accent-amber);
      background: var(--accent-amber-bg);
    }
    .trace-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 5px;
      font-family: 'JetBrains Mono', monospace;
      font-size: 11px;
    }
    .trace-body {
      font-family: 'JetBrains Mono', monospace;
      font-size: 11.5px;
      color: var(--text-secondary);
      white-space: pre-wrap;
      word-break: break-word;
      max-height: 150px;
      overflow-y: auto;
    }

    .prompt-dock {
      padding: 10px 12px;
      border-top: 1px solid var(--border);
      background: var(--bg-elevated);
      display: flex;
      flex-direction: column;
      gap: 8px;
      flex-shrink: 0;
    }
    .prompt-input-row {
      display: flex;
      gap: 8px;
    }
    textarea#agent-prompt {
      flex: 1;
      background: var(--bg-input);
      color: var(--text-primary);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 10px;
      font-family: 'Inter', sans-serif;
      font-size: 12.5px;
      resize: none;
      height: 54px;
    }
    textarea#agent-prompt:focus {
      outline: none;
      border-color: var(--accent-cyan);
    }

    /* BAR CHARTS IN BENCHMARK VIEW */
    .bar-track {
      width: 100%;
      background: var(--bg-base);
      height: 8px;
      border-radius: 4px;
      overflow: hidden;
      display: flex;
    }
    .bar-fill-read { background: var(--accent-cyan); height: 100%; }
    .bar-fill-write { background: var(--accent-amber); height: 100%; }

    @media (max-width: 1180px) {
      .workspace {
        grid-template-columns: 260px 1fr 360px;
      }
    }
  </style>
</head>
<body>

  <!-- TOP COMMAND BAR -->
  <header class="topbar">
    <div class="brand">
      <div class="brand-mark">AI</div>
      <div>
        <div class="brand-title">AION-NOC // Autonomous Network Operations Center</div>
        <div class="brand-sub">Mininet Data Plane • LangGraph Verification Gate • Ollama (qwen2.5:7b)</div>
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
      </select>

      <button class="btn" onclick="runQuickPingAudit()">Ping All Hosts</button>
      <button class="btn" onclick="injectScenario('F0')">Reset Clean Network</button>
      <button class="btn" id="theme-toggle-btn" onclick="toggleTheme()">Light Mode</button>
    </div>
  </header>

  <!-- MAIN 3-COLUMN NOC WORKSPACE -->
  <main class="workspace">

    <!-- COLUMN 1: SCENARIO & FAULT INJECTION MATRIX + ACTIVE ALERTS -->
    <section class="panel">
      <div class="panel-header">
        <span>Fault Injection & Test Matrix</span>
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
          <div class="scenario-card" onclick="injectScenario('G1', this)">
            <div class="sc-top"><span class="sc-id">G1 // UNSEEN TOPO</span><span class="sc-tag">172.16.x.x L3</span></div>
            <div class="sc-desc">Branch topology (client1/web1/gwA/gwB): missing return route.</div>
          </div>
          <div class="scenario-card" onclick="injectScenario('G2', this)">
            <div class="sc-top"><span class="sc-id">G2 // UNSEEN COMPOUND</span><span class="sc-tag">172.16.x.x L3+L2</span></div>
            <div class="sc-desc">Branch topology: missing route on gwA AND web1-eth0 DOWN.</div>
          </div>
        </div>

        <div style="margin-top: 16px; font-weight: 600; font-size: 11px; text-transform: uppercase; color: var(--text-secondary);">
          Live Kernel Telemetry Alerts
        </div>
        <div class="anomaly-list" id="anomaly-container"></div>
      </div>
    </section>

    <!-- COLUMN 2: INTERACTIVE TOPOLOGY MAP & TELEMETRY / BENCHMARK TABLES -->
    <section class="panel">
      <div class="panel-header">
        <span>Live Network Topology & State Inspector</span>
        <div class="center-tabs">
          <button class="tab-btn active" id="tab-btn-inspector" onclick="switchCenterTab('inspector')">Live Node Inspector</button>
          <button class="tab-btn" id="tab-btn-benchmarks" onclick="switchCenterTab('benchmarks')">Thesis Benchmark Results (10/10)</button>
        </div>
      </div>

      <!-- INTERACTIVE SVG TOPOLOGY CANVAS -->
      <div class="topology-container">
        <svg id="topo-svg" viewBox="0 0 780 310"></svg>
        <div class="topo-legend">
          <div class="legend-item"><span class="legend-swatch" style="background: var(--accent-green)"></span> UP / Healthy</div>
          <div class="legend-item"><span class="legend-swatch" style="background: var(--accent-amber)"></span> Route Missing / LowerLayerDown</div>
          <div class="legend-item"><span class="legend-swatch" style="background: var(--accent-red)"></span> Interface DOWN / Subnet Drift</div>
        </div>
      </div>

      <!-- TAB 1: LIVE NODE INTERFACES & ROUTING TABLE -->
      <div class="panel-body" id="view-inspector" style="padding: 0;">
        <table class="noc-table">
          <thead>
            <tr>
              <th style="width: 90px;">Node</th>
              <th style="width: 95px;">Role</th>
              <th style="width: 85px;">Status</th>
              <th>Interfaces (L2 State & IPv4 CIDR)</th>
              <th>Kernel Routing Table (ip route)</th>
            </tr>
          </thead>
          <tbody id="node-table-body"></tbody>
        </table>
      </div>

      <!-- TAB 2: THESIS BENCHMARK EVALUATION SUITE -->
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

    <!-- COLUMN 3: AI AGENT EXECUTION STREAM & NATURAL LANGUAGE COPILOT -->
    <section class="panel">
      <div class="panel-header">
        <span>Autonomous LangGraph Agent Telemetry</span>
        <span class="badge info" id="agent-run-badge">IDLE</span>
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
          <div class="trace-body">Select any fault scenario (F1–F7 or G1–G2) on the left to inject a real network fault into Mininet, then click "Run Autonomous AI Remediation" below to watch the agent diagnose, repair, and verify 0% packet loss live.</div>
        </div>
      </div>

      <div class="prompt-dock">
        <div class="prompt-input-row">
          <textarea id="agent-prompt">Audit this Mininet network. Determine if it is healthy or fix any issues found.</textarea>
        </div>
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

    // THEME SWITCHER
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

    // CENTER TAB SWITCHER
    function switchCenterTab(tab) {
      document.getElementById('view-inspector').style.display = tab === 'inspector' ? 'block' : 'none';
      document.getElementById('view-benchmarks').style.display = tab === 'benchmarks' ? 'block' : 'none';
      document.getElementById('tab-btn-inspector').classList.toggle('active', tab === 'inspector');
      document.getElementById('tab-btn-benchmarks').classList.toggle('active', tab === 'benchmarks');
      if (tab === 'benchmarks') loadBenchmarkResults();
    }

    // FETCH & RENDER LIVE NETWORK STATE
    async function refreshState() {
      const res = await fetch('/api/state');
      const snap = await res.json();
      updateUIWithSnapshot(snap);
    }

    function updateUIWithSnapshot(snap) {
      currentSnapshot = snap;

      // Top status pill
      const pill = document.getElementById('global-status-pill');
      const text = document.getElementById('global-status-text');
      pill.className = 'status-pill ' + snap.overall_status;
      text.textContent = snap.overall_status === 'HEALTHY'
        ? 'NETWORK HEALTHY (0 ANOMALIES)'
        : `${snap.overall_status} // ${snap.anomalies.length} ANOMALY DETECTED`;

      document.getElementById('active-fault-label').textContent = snap.active_fault.split(':')[0];
      document.getElementById('topology-select').value = snap.topology_id;

      // Left anomaly list
      const anomBox = document.getElementById('anomaly-container');
      if (snap.anomalies.length === 0) {
        anomBox.innerHTML = `<div class="anomaly-item healthy">All interfaces UP and all routing tables complete.</div>`;
      } else {
        anomBox.innerHTML = snap.anomalies.map(a =>
          `<div class="anomaly-item ${a.severity}">[${a.node.toUpperCase()}] ${a.message}</div>`
        ).join('');
      }

      // Node Inspector Table
      const tbody = document.getElementById('node-table-body');
      tbody.innerHTML = snap.nodes.map(n => {
        const intfHtml = n.interfaces.length
          ? n.interfaces.map(i => {
              const stClass = i.state === 'UP' ? 'UP' : (i.state === 'DOWN' ? 'DOWN' : 'LOWERLAYERDOWN');
              const ips = i.ips.length ? i.ips.join(', ') : 'no-ip';
              return `<div class="mono" style="margin-bottom:3px;"><span class="badge ${stClass}">${i.state}</span> <strong>${i.intf}</strong>: ${ips}</div>`;
            }).join('')
          : `<span class="mono" style="color:var(--text-muted)">L2 Switch Ports</span>`;

        const routeHtml = n.routes.length
          ? n.routes.map(r => `<div class="mono" style="font-size:11px; color:var(--text-secondary);">${r}</div>`).join('')
          : `<span class="mono" style="color:var(--accent-red)">(empty routing table)</span>`;

        return `<tr>
          <td class="mono" style="font-weight:700;">${n.id}</td>
          <td><span class="badge info">${n.role}</span></td>
          <td><span class="badge ${n.status}">${n.status.toUpperCase()}</span></td>
          <td>${intfHtml}</td>
          <td>${routeHtml}</td>
        </tr>`;
      }).join('');

      renderTopologySVG(snap);
    }

    // DYNAMIC SVG TOPOLOGY RENDERER
    function renderTopologySVG(snap) {
      const svg = document.getElementById('topo-svg');
      const isBranch = snap.topology_id === 'branch';

      // Coordinates tailored for Enterprise (h1..h4, s1..s2, r1..r2) and Branch (client1, web1, s3..s4, gwA..gwB)
      const coords = isBranch ? {
        'client1': { x: 95,  y: 155 },
        's3':      { x: 235, y: 155 },
        'gwA':     { x: 345, y: 155 },
        'gwB':     { x: 455, y: 155 },
        's4':      { x: 565, y: 155 },
        'web1':    { x: 695, y: 155 }
      } : {
        'h1': { x: 85,  y: 85  },
        'h2': { x: 85,  y: 225 },
        's1': { x: 220, y: 155 },
        'r1': { x: 335, y: 155 },
        'r2': { x: 455, y: 155 },
        's2': { x: 570, y: 155 },
        'h3': { x: 700, y: 85  },
        'h4': { x: 700, y: 225 }
      };

      const style = getComputedStyle(document.documentElement);
      const colGreen = style.getPropertyValue('--accent-green').trim();
      const colRed = style.getPropertyValue('--accent-red').trim();
      const colAmber = style.getPropertyValue('--accent-amber').trim();
      const colBorder = style.getPropertyValue('--border').trim();
      const colText = style.getPropertyValue('--text-primary').trim();
      const colMuted = style.getPropertyValue('--text-secondary').trim();
      const colNodeFill = style.getPropertyValue('--node-fill').trim();

      let html = '';

      // Draw Links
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

        // Midpoint interface labels
        const mx = (p1.x + p2.x) / 2;
        const my = (p1.y + p2.y) / 2 - 7;
        html += `<text x="${mx}" y="${my}" text-anchor="middle" fill="${colMuted}"
                  font-family="JetBrains Mono" font-size="9.5">${l.source_intf} ↔ ${l.target_intf}</text>`;
      }

      // Draw Nodes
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

        if (n.role === 'Router') {
          html += `<circle cx="${pt.x}" cy="${pt.y}" r="24" fill="${colNodeFill}" stroke="${stroke}" stroke-width="2.5"/>`;
        } else if (n.role === 'L2-Switch') {
          html += `<rect x="${pt.x - 22}" y="${pt.y - 16}" width="44" height="32" rx="4" fill="${colNodeFill}" stroke="${stroke}" stroke-width="2"/>`;
        } else {
          html += `<rect x="${pt.x - 26}" y="${pt.y - 20}" width="52" height="40" rx="7" fill="${colNodeFill}" stroke="${stroke}" stroke-width="2.5"/>`;
        }

        html += `<text x="${pt.x}" y="${pt.y + 4}" text-anchor="middle" fill="${colText}"
                  font-family="JetBrains Mono" font-weight="700" font-size="12">${n.id}</text>`;
        html += `<text x="${pt.x}" y="${pt.y + 38}" text-anchor="middle" fill="${colMuted}"
                  font-family="JetBrains Mono" font-size="10">${ipLabel}</text>`;
      }

      svg.innerHTML = html;
    }

    // INJECT FAULT SCENARIO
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

    // STREAM AUTONOMOUS AGENT EXECUTION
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
                <div class="trace-card" id="turn-card-${evt.turn}">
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

    // LOAD BENCHMARK CSV RESULTS
    async function loadBenchmarkResults() {
      const res = await fetch('/api/benchmarks');
      const data = await res.json();
      const tbody = document.getElementById('benchmark-table-body');
      if (!data.results || data.results.length === 0) {
        tbody.innerHTML = `<tr><td colspan="8" class="mono">No benchmark_results.csv found yet. Run experiments/run_benchmarks.py first.</td></tr>`;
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