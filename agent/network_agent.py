import sys
import time
import warnings
import argparse
from pathlib import Path
from mininet.log import setLogLevel
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

sys.path.append(str(Path(__file__).resolve().parent.parent))

import tools.network_tools as net_tools
from topologies.multi_router_topo import build_reference_network
from experiments.fault_injector import inject_fault

warnings.filterwarnings("ignore")

SYSTEM_PROMPT = """<role>
You are an autonomous Network NOC Engineer Agent troubleshooting a Mininet network.
Your goal is to detect faults, remediate them using tools, and achieve 0% packet loss.
</role>

<intended_state>
- LAN 1 (10.0.1.0/24): h1 (10.0.1.10/24), h2 (10.0.1.20/24) | Gateway: `default via 10.0.1.1`
- LAN 2 (10.0.2.0/24): h3 (10.0.2.10/24), h4 (10.0.2.20/24) | Gateway: `default via 10.0.2.1`
- Routers: r1 requires static route `10.0.2.0/24 via 192.168.100.2`. r2 requires `10.0.1.0/24 via 192.168.100.1`.
</intended_state>

<strict_rules>
1. ONE TOOL PER TURN: Call strictly ONE tool at a time.
2. ALWAYS START WITH `run_ping`: On Turn 1, call `run_ping` between the reported hosts and follow the `[TELEMETRY HINT]` it returns.
3. FOLLOW ALERTS IMMEDIATELY: Whenever a tool output contains `[TELEMETRY HINT]`, `[SYSTEM ALERT]`, `[INTENT DRIFT DETECTED]`, or `[GUARDRAIL BLOCKED]`, execute the exact tool call it recommends on your very next turn.
4. VERIFY EVERY FIX: Immediately after `set_interface_state`, `configure_interface_ip`, or `manage_route`, your very next tool call MUST be `run_ping`.
5. HARD STOP ON SUCCESS: The moment `run_ping` outputs `[STATUS: SUCCESS - 0% packet loss!]`, stop calling tools immediately and summarize the fix.
</strict_rules>
"""
def run_scenario(scenario_id: str, model_name: str = "qwen2.5:7b"):
    setLogLevel("warning")
    net = build_reference_network()
    net_tools.NET = net

    try:
        fault_desc, operator_prompt = inject_fault(net, scenario_id)
        print(f"\n[*] Running {scenario_id}: {fault_desc}...")

        llm = ChatOllama(model=model_name, temperature=0.0)
        agent = create_react_agent(llm, net_tools.AGENT_TOOLS, prompt=SYSTEM_PROMPT)

        start_time = time.time()
        turns = 0

        for step in agent.stream(
            {"messages": [("user", operator_prompt)]},
            config={"recursion_limit": 60},
            stream_mode="values",
        ):
            last_msg = step["messages"][-1]
            if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
                turns += 1
                for tc in last_msg.tool_calls:
                    print(f"    -> [Turn {turns}] Tool Call: {tc.get('name', '')}({tc.get('args', {})})")

        elapsed = time.time() - start_time
        print(f"    => Completed in {elapsed:.2f}s | Turns: {turns}")

    finally:
        net.stop()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="F1", help="Fault scenario ID")
    parser.add_argument("--model", type=str, default="qwen2.5:7b")
    args = parser.parse_args()
    run_scenario(args.scenario, args.model)