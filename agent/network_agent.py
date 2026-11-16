import re
import sys
import warnings
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

sys.path.append(str(Path(__file__).resolve().parent.parent))
import tools.network_tools as net_tools

warnings.filterwarnings("ignore", category=DeprecationWarning)

SYSTEM_PROMPT = """<role>
You are an autonomous Network Engineering AI Agent capable of inspecting, diagnosing, and repairing ANY Mininet network topology across Layer 2 (switching/links), Layer 3 (IPv4/routing), Layer 4 (iptables firewall ACLs), and Link QoS (tc netem latency/packet loss).
You do not rely on hardcoded hostnames or fixed IP plans—you discover the topology and diagnose faults systematically from live evidence.
</role>

<systematic_methodology>
Follow this disciplined engineering workflow on every task:
1. INITIAL ASSESSMENT:
   - If the user reports a specific failing or degraded pair (e.g., "h1 cannot reach 10.0.2.10"), call `run_ping` between them on Turn 1.
   - If the user asks you to audit an unfamiliar network without specifying a fault, call `audit_network_health` on Turn 1.
   - If `audit_network_health` or `run_ping` confirms 0% packet loss and normal latency (<100ms) on Turn 1, make ZERO changes and stop immediately.

2. FIX-ON-SIGHT DIAGNOSTIC DISCIPLINE (CRITICAL):
   - Do NOT inspect every node in the network before taking action!
   - Inspect nodes one at a time (`get_node_interfaces`, `get_routing_table`, `get_firewall_rules`, or `inspect_link_qos`).
   - THE MOMENT a tool output contains an `Anomaly:` line, your VERY NEXT tool call MUST be the exact remediation tool (`set_interface_state`, `configure_interface_ip`, `manage_route`, `manage_firewall_rule`, or `reset_link_qos`) to fix that anomaly!
   - If `run_ping` reports `[QOS DEGRADATION DETECTED]` (high latency or partial packet loss), call `inspect_link_qos` on the routers and clear the impaired interface with `reset_link_qos`.

3. LINUX NETWORKING RULES:
   - `LOWERLAYERDOWN` on an interface means the peer interface on the OTHER end of the link is administratively `DOWN`. Bring the `DOWN` peer interface `up`.
   - Flushing an IP (`configure_interface_ip`) or bringing a router link `up` (`set_interface_state`) clears dependent routes. Always check the tool output after a write action: if a default route or static route is missing, add it with `manage_route` immediately.

4. MANDATORY VERIFICATION:
   - After applying a fix, call `run_ping` to verify 0% packet loss and normal latency (<100ms).
   - Once `run_ping` reports `[VERIFIED: Healthy connectivity achieved...]`, stop calling tools and summarize the root cause and fix.
</systematic_methodology>
"""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    verification_attempts: int


def build_network_agent(model_name: str = "qwen2.5:7b", temperature: float = 0.0, seed: int = 42):
    """
    Builds a stateful LangGraph agent with a topology-agnostic Verification Gate node
    that validates both 0% packet loss and low RTT latency (<100ms) before termination.
    """
    net_tools.reset_agent_memory()

    llm = ChatOllama(
        model=model_name,
        temperature=temperature,
        num_ctx=8192,
        seed=seed,
    ).bind_tools(net_tools.AGENT_TOOLS)

    def reasoner_node(state: AgentState):
        msgs = state["messages"]
        if not msgs or not isinstance(msgs[0], SystemMessage):
            msgs = [SystemMessage(content=SYSTEM_PROMPT)] + list(msgs)
        response = llm.invoke(msgs)

        if getattr(response, "tool_calls", None) and len(response.tool_calls) > 1:
            response.tool_calls = [response.tool_calls[0]]
        return {"messages": [response]}

    def verification_gate_node(state: AgentState):
        attempts = state.get("verification_attempts", 0)
        if not net_tools.NET or attempts >= 4:
            return {"verification_attempts": attempts + 1}

        # 1. If running a Global Network Audit ("Audit this Mininet network..."), verify ALL nodes & host pairs!
        if net_tools.MEMORY.is_global_audit:
            with net_tools.CMD_LOCK:
                remaining = net_tools._scan_global_anomalies()
            if remaining:
                feedback = HumanMessage(
                    content=(
                        f"[AUTOMATED VERIFICATION GATE FAILED]: You stopped calling tools, but the global network audit "
                        f"shows {len(remaining)} unresolved anomaly/anomalies remaining:\n"
                        + "\n".join(f"- {a}" for a in remaining[:4])
                        + "\nContinue calling the remediation tools until every anomaly above is fixed!"
                    )
                )
                return {
                    "messages": [feedback],
                    "verification_attempts": attempts + 1,
                }
            return {"verification_attempts": attempts + 1}

        # 2. Otherwise, verify the specific source/destination pair
        src_node = net_tools.MEMORY.active_src
        dst_ip = net_tools.MEMORY.active_dst

        if not src_node or not dst_ip:
            user_text = ""
            for m in state["messages"]:
                if isinstance(m, HumanMessage):
                    user_text = m.content
                    break
            ip_matches = re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", user_text)
            if len(ip_matches) >= 2:
                dst_ip = ip_matches[-1]
            for h in net_tools.NET.hosts:
                if re.search(rf"\b{re.escape(h.name)}\b", user_text):
                    src_node = h.name
                    break

        if src_node and dst_ip and src_node in net_tools.NET:
            with net_tools.CMD_LOCK:
                ping_out = net_tools.NET[src_node].cmd(f"ping -c 4 -i 0.2 -W 1 {dst_ip}").strip()
            rtt_match = re.search(r"rtt min/avg/max/mdev = [\d\.]+/([\d\.]+)/", ping_out)
            avg_rtt = float(rtt_match.group(1)) if rtt_match else 999.0

            if " 0% packet loss" not in ping_out or avg_rtt >= 100.0:
                diag = net_tools._analyze_bidirectional_path(src_node, dst_ip)
                feedback = HumanMessage(
                    content=(
                        f"[AUTOMATED VERIFICATION GATE FAILED]: You stopped calling tools, but live verification "
                        f"`ping {src_node} -> {dst_ip}` STILL FAILS OR IS DEGRADED (avg RTT={avg_rtt:.1f}ms)!\n"
                        f"Unresolved Anomaly on Network: {diag}\n"
                        f"Call the appropriate remediation tool (`set_interface_state`, `configure_interface_ip`, "
                        f"`manage_route`, `manage_firewall_rule`, or `reset_link_qos`) to fix this anomaly, then verify with `run_ping`."
                    )
                )
                return {
                    "messages": [feedback],
                    "verification_attempts": attempts + 1,
                }
        return {"verification_attempts": attempts + 1}

    def route_after_reasoner(state: AgentState) -> Literal["tools", "verify"]:
        last_msg = state["messages"][-1]
        if getattr(last_msg, "tool_calls", None):
            return "tools"
        return "verify"

    def route_after_verify(state: AgentState) -> Literal["reasoner", "__end__"]:
        last_msg = state["messages"][-1]
        if isinstance(last_msg, HumanMessage) and "[AUTOMATED VERIFICATION GATE FAILED]" in last_msg.content:
            return "reasoner"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("reasoner", reasoner_node)
    graph.add_node("tools", ToolNode(net_tools.AGENT_TOOLS))
    graph.add_node("verify", verification_gate_node)

    graph.add_edge(START, "reasoner")
    graph.add_conditional_edges("reasoner", route_after_reasoner, {"tools": "tools", "verify": "verify"})
    graph.add_edge("tools", "reasoner")
    graph.add_conditional_edges("verify", route_after_verify, {"reasoner": "reasoner", "__end__": END})

    return graph.compile()