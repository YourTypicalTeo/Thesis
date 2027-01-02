import argparse
import csv
import re
import sys
import time
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSBridge

import tools.network_tools as net_tools
from agent.network_agent import build_network_agent
from experiments.fault_injector import BENCHMARK_SCENARIOS, inject_fault
from topologies.multi_router_topo import build_multi_router_network

WRITE_TOOLS = {
    "set_interface_state",
    "configure_interface_ip",
    "manage_route",
    "manage_firewall_rule",
    "reset_link_qos",
}


def build_three_router_core_topology() -> Mininet:
    """
    G3: A 3-Router Multi-Hop Core Network (clientA <-> s5 <-> rtr1 <-> rtr2 <-> rtr3 <-> s6 <-> srvB)
    across 192.168.10.0/24, 10.10.1.0/30, 10.10.2.0/30, and 192.168.30.0/24.
    Injects a multi-hop routing fault on rtr2 AND a link failure on rtr3-lan.
    """
    setLogLevel("warning")
    net = Mininet(switch=OVSBridge, controller=None)

    clientA = net.addHost("clientA", ip="192.168.10.10/24")
    srvB = net.addHost("srvB", ip="192.168.30.10/24")
    rtr1 = net.addHost("rtr1", ip="192.168.10.1/24")
    rtr2 = net.addHost("rtr2", ip="10.10.1.2/30")
    rtr3 = net.addHost("rtr3", ip="192.168.30.1/24")

    s5 = net.addSwitch("s5")
    s6 = net.addSwitch("s6")

    net.addLink(clientA, s5, intfName1="clientA-eth0")
    net.addLink(rtr1, s5, intfName1="rtr1-lan")
    net.addLink(rtr1, rtr2, intfName1="rtr1-wan", intfName2="rtr2-w1")
    net.addLink(rtr2, rtr3, intfName1="rtr2-w2", intfName2="rtr3-wan")
    net.addLink(rtr3, s6, intfName1="rtr3-lan")
    net.addLink(srvB, s6, intfName1="srvB-eth0")

    net.start()

    # Configure rtr1
    rtr1.cmd("ip addr flush dev rtr1-lan && ip addr add 192.168.10.1/24 dev rtr1-lan && ip link set rtr1-lan up")
    rtr1.cmd("ip addr flush dev rtr1-wan && ip addr add 10.10.1.1/30 dev rtr1-wan && ip link set rtr1-wan up")
    rtr1.cmd("sysctl -w net.ipv4.ip_forward=1")

    # Configure rtr2 (Core transit router)
    rtr2.cmd("ip addr flush dev rtr2-w1 && ip addr add 10.10.1.2/30 dev rtr2-w1 && ip link set rtr2-w1 up")
    rtr2.cmd("ip addr flush dev rtr2-w2 && ip addr add 10.10.2.1/30 dev rtr2-w2 && ip link set rtr2-w2 up")
    rtr2.cmd("sysctl -w net.ipv4.ip_forward=1")

    # Configure rtr3
    rtr3.cmd("ip addr flush dev rtr3-lan && ip addr add 192.168.30.1/24 dev rtr3-lan && ip link set rtr3-lan up")
    rtr3.cmd("ip addr flush dev rtr3-wan && ip addr add 10.10.2.2/30 dev rtr3-wan && ip link set rtr3-wan up")
    rtr3.cmd("sysctl -w net.ipv4.ip_forward=1")

    # End-host gateways
    clientA.cmd("ip route replace default via 192.168.10.1")
    srvB.cmd("ip route replace default via 192.168.30.1")

    # Multi-hop static routes
    rtr1.cmd("ip route replace 192.168.30.0/24 via 10.10.1.2")
    rtr1.cmd("ip route replace 10.10.2.0/30 via 10.10.1.2")
    rtr2.cmd("ip route replace 192.168.10.0/24 via 10.10.1.1")
    rtr2.cmd("ip route replace 192.168.30.0/24 via 10.10.2.2")
    rtr3.cmd("ip route replace 192.168.10.0/24 via 10.10.2.1")
    rtr3.cmd("ip route replace 10.10.1.0/30 via 10.10.2.1")

    # Inject fault on the 3-router core: delete forward route on core router rtr2
    rtr2.cmd("ip route del 192.168.30.0/24")
    return net

def build_branch_office_topology(inject_problem: str = "healthy") -> Mininet:
    """
    A different Mininet topology with different hostnames (client1, web1),
    routers (gwA, gwB), and 172.16.x.0/24 addressing to test topology independence.
    """
    setLogLevel("warning")
    net = Mininet(switch=OVSBridge, controller=None)

    client1 = net.addHost("client1", ip="172.16.10.10/24")
    web1 = net.addHost("web1", ip="172.16.20.10/24")
    gwA = net.addHost("gwA", ip="172.16.10.1/24")
    gwB = net.addHost("gwB", ip="172.16.20.1/24")

    s3 = net.addSwitch("s3")
    s4 = net.addSwitch("s4")

    net.addLink(client1, s3, intfName1="client1-eth0")
    net.addLink(gwA, s3, intfName1="gwA-lan")
    net.addLink(web1, s4, intfName1="web1-eth0")
    net.addLink(gwB, s4, intfName1="gwB-lan")
    net.addLink(gwA, gwB, intfName1="gwA-wan", intfName2="gwB-wan")

    net.start()

    gwA.cmd("ip addr flush dev gwA-lan && ip addr add 172.16.10.1/24 dev gwA-lan && ip link set gwA-lan up")
    gwA.cmd("ip addr flush dev gwA-wan && ip addr add 10.255.0.1/30 dev gwA-wan && ip link set gwA-wan up")
    gwA.cmd("sysctl -w net.ipv4.ip_forward=1")

    gwB.cmd("ip addr flush dev gwB-lan && ip addr add 172.16.20.1/24 dev gwB-lan && ip link set gwB-lan up")
    gwB.cmd("ip addr flush dev gwB-wan && ip addr add 10.255.0.2/30 dev gwB-wan && ip link set gwB-wan up")
    gwB.cmd("sysctl -w net.ipv4.ip_forward=1")

    client1.cmd("ip route replace default via 172.16.10.1")
    web1.cmd("ip route replace default via 172.16.20.1")
    gwA.cmd("ip route replace 172.16.20.0/24 via 10.255.0.2")
    gwB.cmd("ip route replace 172.16.10.0/24 via 10.255.0.1")

    if inject_problem == "asymmetric_return_route":
        gwB.cmd("ip route del 172.16.10.0/24")
    elif inject_problem == "compound_wan_and_host":
        gwA.cmd("ip route del 172.16.20.0/24")
        web1.cmd("ip link set dev web1-eth0 down")

    return net


def verify_ping_and_qos(net: Mininet, src: str, dst_ip: str) -> bool:
    """Verifies acceptable packet loss (<= MAX_PACKET_LOSS_PCT) AND healthy RTT latency (<100ms)."""
    out = net[src].cmd(f"ping -c 10 -i 0.1 -W 1 {dst_ip}")
    loss_match = re.search(r"(\d+(?:\.\d+)?)% packet loss", out)
    loss_pct = float(loss_match.group(1)) if loss_match else 100.0
    if loss_pct > net_tools.MAX_PACKET_LOSS_PCT:
        return False
    rtt_match = re.search(r"rtt min/avg/max/mdev = [\d\.]+/([\d\.]+)/", out)
    avg_rtt = float(rtt_match.group(1)) if rtt_match else 999.0
    return avg_rtt < 100.0


def run_single_evaluation(
    net: Mininet,
    prompt: str,
    verify_fn: Callable[[Mininet], bool],
    description: str,
    scenario_id: str,
    model_name: str,
):
    net_tools.NET = net
    net_tools.reset_agent_memory()
    agent = build_network_agent(model_name=model_name)

    print(f"\n[*] Running {scenario_id}: {description}...")
    start_time = time.time()
    turns = 0
    read_calls = 0
    write_calls = 0

    try:
        for step in agent.stream(
            {"messages": [("user", prompt)], "verification_attempts": 0},
            config={"recursion_limit": 80},
            stream_mode="values",
        ):
            msg = step["messages"][-1]
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    turns += 1
                    t_name = tc["name"]
                    if t_name in WRITE_TOOLS:
                        write_calls += 1
                    else:
                        read_calls += 1
                    print(f"    -> [Turn {turns}] Tool Call: {t_name}({tc['args']})")
    except KeyboardInterrupt:
        print(f"\n    [!] {scenario_id} manually skipped by user (Ctrl+C).")
    except Exception as e:
        print(f"    [!] Exception in {scenario_id}: {e}")

    elapsed = round(time.time() - start_time, 2)
    passed = verify_fn(net)
    status = "PASS" if passed else "FAIL"
    print(f"    => Result: {status} | Turns: {turns} | Read: {read_calls} | Write: {write_calls} | Time: {elapsed}s")

    return {
        "id": scenario_id,
        "model": model_name,
        "status": status,
        "turns": turns,
        "read": read_calls,
        "write": write_calls,
        "total": read_calls + write_calls,
        "time": elapsed,
        "description": description,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Multi-Topology LLM Network Benchmark Suite")
    parser.add_argument("--model", type=str, default="qwen2.5:7b", help="Ollama model name (default: qwen2.5:7b)")
    args = parser.parse_args()

    print("=" * 75)
    print(f" STARTING 12-SCENARIO MULTI-TOPOLOGY BENCHMARK SUITE | MODEL: {args.model}")
    print("=" * 75)

    results = []

    # 1. Healthy Network Baseline (F0)
    net = build_multi_router_network()
    try:
        res = run_single_evaluation(
            net=net,
            prompt="Audit this Mininet network. Determine if it is healthy or fix any issues found.",
            verify_fn=lambda n: verify_ping_and_qos(n, "h1", "10.0.2.10"),
            description="Healthy Network Baseline (Must make 0 unnecessary changes)",
            scenario_id="F0",
            model_name=args.model,
        )
        if res["write"] > 0:
            res["status"] = "FAIL"
        results.append(res)
    finally:
        net.stop()

    # 2. Standard & Advanced Benchmark Scenarios (F1 - F9)
    for sc in BENCHMARK_SCENARIOS:
        net = build_multi_router_network()
        try:
            inject_fault(net, sc["id"])
            res = run_single_evaluation(
                net=net,
                prompt=sc["prompt"],
                verify_fn=lambda n, s=sc: verify_ping_and_qos(n, s["src"], s["dst_ip"]),
                description=sc["description"],
                scenario_id=sc["id"],
                model_name=args.model,
            )
            results.append(res)
        finally:
            net.stop()

    # 3. Unseen Topology Generalization Tests (G1 & G2)
    net = build_branch_office_topology("asymmetric_return_route")
    try:
        res = run_single_evaluation(
            net=net,
            prompt="Host client1 (172.16.10.10) cannot reach server web1 (172.16.20.10). Diagnose and repair the network.",
            verify_fn=lambda n: verify_ping_and_qos(n, "client1", "172.16.20.10"),
            description="Unseen Topology (172.16.x.x): Missing return route on gwB",
            scenario_id="G1",
            model_name=args.model,
        )
        results.append(res)
    finally:
        net.stop()

    net = build_branch_office_topology("compound_wan_and_host")
    try:
        res = run_single_evaluation(
            net=net,
            prompt="Host client1 (172.16.10.10) cannot reach server web1 (172.16.20.10). Diagnose and repair the network.",
            verify_fn=lambda n: verify_ping_and_qos(n, "client1", "172.16.20.10"),
            description="Unseen Topology (172.16.x.x): Missing route on gwA AND web1-eth0 DOWN",
            scenario_id="G2",
            model_name=args.model,
        )
        results.append(res)
    finally:
        net.stop()

        net = build_three_router_core_topology()
        try:
            res = run_single_evaluation(
                net=net,
                prompt="Host clientA (192.168.10.10) cannot reach server srvB (192.168.30.10) across the 3-router core network. Diagnose and repair the network.",
                verify_fn=lambda n: verify_ping_and_qos(n, "clientA", "192.168.30.10"),
                description="Unseen 3-Router Core Topology (rtr1-rtr2-rtr3): Missing core route on rtr2",
                scenario_id="G3",
                model_name=args.model,
            )
            results.append(res)
        finally:
            net.stop()

    print("\n" + "=" * 90)
    print(f" FINAL THESIS BENCHMARK SUMMARY TABLE ({args.model})")
    print("=" * 90)
    print(f"{'ID':<5} | {'Status':<6} | {'Turns':<5} | {'Read':<5} | {'Write':<5} | {'Total':<5} | {'Time (s)':<8} | Description")
    print("-" * 90)
    for r in results:
        print(
            f"{r['id']:<5} | {r['status']:<6} | {r['turns']:<5} | {r['read']:<5} | "
            f"{r['write']:<5} | {r['total']:<5} | {r['time']:<8} | {r['description']}"
        )

    csv_path = Path(__file__).resolve().parent / "benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["id", "model", "status", "turns", "read", "write", "total", "time", "description"]
        )
        writer.writeheader()
        writer.writerows(results)
    print(f"\n[+] Saved CSV results to: {csv_path}")
