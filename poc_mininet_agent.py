import sys
import warnings
from pathlib import Path
from mininet.net import Mininet
from mininet.node import OVSBridge
from mininet.log import setLogLevel
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
#PROOF OF CONCEPT PY SCRIPT
# Εισαγωγή της κεντρικής εργαλειοθήκης με τα Semantic Guardrails
sys.path.append(str(Path(__file__).resolve().parent))
import tools.network_tools as net_tools

warnings.filterwarnings("ignore", category=DeprecationWarning)


# ---------------------------------------------------------
# 1. MININET TOPOLOGY & FAULT INJECTION (Proof of Concept)
# ---------------------------------------------------------
def start_test_network():
    setLogLevel("warning")
    net = Mininet(switch=OVSBridge, controller=None)

    h1 = net.addHost("h1", ip="10.0.1.10/24")
    h2 = net.addHost("h2", ip="10.0.1.20/24")
    s1 = net.addSwitch("s1")

    net.addLink(h1, s1)
    net.addLink(h2, s1)
    net.start()

    # FAULT INJECTION: Bring down h2's interface
    print("[!] Injecting Fault: Setting h2-eth0 to DOWN...")
    h2.cmd("ip link set dev h2-eth0 down")

    return net


# ---------------------------------------------------------
# 2. MAIN EXECUTION LOOP
# ---------------------------------------------------------
if __name__ == "__main__":
    net = start_test_network()
    # Σύνδεση του τοπικού δικτύου με την κεντρική εργαλειοθήκη
    net_tools.NET = net

    try:
        llm = ChatOllama(model="qwen2.5:7b", temperature=0.0)

        # Απλοποιημένο Prompt για το PoC, εναρμονισμένο με τους νέους κανόνες
        system_prompt = (
            "<role>\n"
            "You are an autonomous Network Troubleshooting AI Agent connected to a live Mininet network.\n"
            "</role>\n"
            "<strict_rules>\n"
            "1. ONE TOOL PER TURN: Do not bundle tool calls.\n"
            "2. REACT IMMEDIATELY: If a tool output contains an `[ALERT]`, `[TELEMETRY HINT]`, or `[GUARDRAIL BLOCKED]`, execute the suggested fix exactly as instructed on the very next turn.\n"
            "3. VERIFY FIXES: After applying a fix, your very next tool call MUST be `run_ping`.\n"
            "4. STOPPING CONDITION: If `run_ping` outputs SUCCESS (0% packet loss), stop calling tools immediately.\n"
            "</strict_rules>"
        )

        # Φορτώνουμε τα εργαλεία από το net_tools.AGENT_TOOLS
        agent = create_react_agent(llm, net_tools.AGENT_TOOLS, prompt=system_prompt)
        query = "Host h1 (10.0.1.10) cannot reach host h2 (10.0.1.20). Diagnose and fix the network fault."

        print(f"\n[Operator Request]: {query}\n" + "=" * 65)

        for step in agent.stream(
                {"messages": [("user", query)]},
                config={"recursion_limit": 25},
                stream_mode="values",
        ):
            step["messages"][-1].pretty_print()

    finally:
        print("\n[*] Cleaning up Mininet network...")
        net.stop()