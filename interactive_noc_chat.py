import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import HumanMessage

import tools.network_tools as net_tools
from agent.network_agent import build_network_agent
from experiments.fault_injector import inject_fault
from topologies.multi_router_topo import build_multi_router_network


def start_interactive_chat():
    print("=" * 70)
    print(" AUTONOMOUS MININET NOC ASSISTANT - INTERACTIVE SESSION")
    print("=" * 70)
    print("Commands: '/inject F1'..'F7' to inject a fault | '/reset' for clean net | '/exit' to quit\n")

    net = build_multi_router_network()
    net_tools.NET = net
    agent = build_network_agent(model_name="qwen2.5:7b")
    conversation_history = []

    try:
        while True:
            user_input = input("\n[NOC Operator] > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("/exit", "exit", "quit"):
                break

            if user_input.lower() == "/reset":
                net.stop()
                net = build_multi_router_network()
                net_tools.NET = net
                net_tools.reset_agent_memory()
                conversation_history.clear()
                print("[+] Network reset to healthy state and working memory cleared.")
                continue

            if user_input.lower().startswith("/inject "):
                fault_id = user_input.split()[1].upper()
                try:
                    desc = inject_fault(net, fault_id)
                    net_tools.reset_agent_memory()
                    print(f"[!] Injected {desc}")
                except ValueError as err:
                    print(f"[!] {err}")
                continue

            conversation_history.append(HumanMessage(content=user_input))
            for step in agent.stream(
                {"messages": conversation_history, "verification_attempts": 0},
                config={"recursion_limit": 50},
                stream_mode="values",
            ):
                last_msg = step["messages"][-1]
                if getattr(last_msg, "tool_calls", None):
                    for tc in last_msg.tool_calls:
                        print(f"  [Agent Tool] -> {tc['name']}({tc['args']})")

            final_msg = step["messages"][-1]
            conversation_history = step["messages"]
            print(f"\n[AI Network Agent]:\n{final_msg.content}")

    finally:
        print("\n[*] Stopping Mininet network...")
        net.stop()


if __name__ == "__main__":
    start_interactive_chat()