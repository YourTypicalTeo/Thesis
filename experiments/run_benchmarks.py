import csv
import sys
import time
import warnings
from pathlib import Path
from mininet.log import setLogLevel
from mininet.clean import cleanup
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

sys.path.append(str(Path(__file__).resolve().parent.parent))

import tools.network_tools as net_tools
from topologies.multi_router_topo import build_reference_network
from experiments.fault_injector import inject_fault
from agent.network_agent import SYSTEM_PROMPT

warnings.filterwarnings("ignore")

READ_TOOLS = {"get_topology_summary", "run_ping", "run_traceroute", "get_node_interfaces", "get_routing_table"}
WRITE_TOOLS = {"set_interface_state", "configure_interface_ip", "manage_route"}

# Ground-truth verification pairs (src_node, dst_ip) for each scenario
VERIFICATION_TARGETS = {
    "F1": ("h1", "10.0.1.20"),
    "F2": ("h1", "10.0.2.10"),
    "F3": ("h1", "10.0.2.10"),
    "F4": ("h1", "10.0.2.10"),
    "F5": ("h1", "10.0.2.10"),
    "F6": ("h1", "10.0.2.20"),
    "F7": ("h1", "10.0.2.10"),
}


def verify_ground_truth(net, scenario_id: str) -> bool:
    """Runs an independent ping outside the LLM agent to verify if connectivity is truly restored."""
    src, dst_ip = VERIFICATION_TARGETS[scenario_id]
    out = net[src].cmd(f"ping -c 2 -W 1 {dst_ip}")
    return " 0% packet loss" in out


def evaluate_all_scenarios(model_name: str = "qwen2.5:7b"):
    setLogLevel("error")
    scenarios = ["F1", "F2", "F3", "F4", "F5", "F6", "F7"]
    results = []

    print(f"\n======================================================================")
    print(f" STARTING AUTOMATED BENCHMARK SUITE | MODEL: {model_name}")
    print(f"======================================================================")

    for sc_id in scenarios:
        cleanup()
        net = build_reference_network()
        net_tools.NET = net

        try:
            fault_desc, prompt = inject_fault(net, sc_id)
            print(f"\n[*] Running {sc_id}: {fault_desc}...")

            llm = ChatOllama(model=model_name, temperature=0.0)
            agent = create_react_agent(llm, net_tools.AGENT_TOOLS, prompt=SYSTEM_PROMPT)

            start_t = time.time()
            read_calls = 0
            write_calls = 0
            turns = 0

            for step in agent.stream(
                {"messages": [("user", prompt)]},
                config={"recursion_limit": 60},
                stream_mode="values",
            ):
                last_msg = step["messages"][-1]
                if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                    turns += 1
                    for tc in last_msg.tool_calls:
                        t_name = tc.get("name", "")
                        if t_name in READ_TOOLS:
                            read_calls += 1
                        elif t_name in WRITE_TOOLS:
                            write_calls += 1
                        print(f"    -> [Turn {turns}] Tool Call: {t_name}({tc.get('args', {})})")

            elapsed = round(time.time() - start_t, 2)
            resolved = verify_ground_truth(net, sc_id)
            status = "PASS" if resolved else "FAIL"

            print(f"    => Result: {status} | Turns: {turns} | Read: {read_calls} | Write: {write_calls} | Time: {elapsed}s")

            results.append({
                "Scenario": sc_id,
                "Description": fault_desc.split(": ", 1)[1],
                "Status": status,
                "Turns": turns,
                "Read_Calls": read_calls,
                "Write_Calls": write_calls,
                "Total_Tools": read_calls + write_calls,
                "Time_s": elapsed,
            })

        except Exception as e:
            print(f"    [!] Exception in {sc_id}: {type(e).__name__}: {e}")
            results.append({
                "Scenario": sc_id,
                "Description": "Error during execution",
                "Status": "ERROR",
                "Turns": 0,
                "Read_Calls": 0,
                "Write_Calls": 0,
                "Total_Tools": 0,
                "Time_s": 0.0,
            })
        finally:
            net.stop()
            cleanup()

    # Save CSV
    csv_path = Path(__file__).resolve().parent / "benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Print Summary Table
    print("\n======================================================================")
    print(" FINAL THESIS BENCHMARK SUMMARY TABLE")
    print("======================================================================")
    print(f"{'ID':<4} | {'Status':<6} | {'Turns':<5} | {'Read':<5} | {'Write':<5} | {'Total':<5} | {'Time (s)':<8} | {'Description'}")
    print("-" * 85)
    for r in results:
        print(f"{r['Scenario']:<4} | {r['Status']:<6} | {r['Turns']:<5} | {r['Read_Calls']:<5} | {r['Write_Calls']:<5} | {r['Total_Tools']:<5} | {r['Time_s']:<8} | {r['Description']}")
    print(f"\n[+] Saved CSV results to: {csv_path}")


if __name__ == "__main__":
    evaluate_all_scenarios()