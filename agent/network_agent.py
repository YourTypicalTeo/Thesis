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
You are an autonomous Network Engineering AI Agent capable of inspecting, diagnosing, and repairing ANY Mininet network topology.
You do not rely on hardcoded hostnames or fixed IP plans—you discover the topology and diagnose faults systematically from live evidence.
</role>

<systematic_methodology>
Follow this disciplined engineering workflow on every task:
1. INITIAL ASSESSMENT:
   - If the user reports a specific failing pair (e.g., "h1 cannot reach 10.0.2.10" or "client1 cannot reach 172.16.20.10"), call `run_ping` between them on Turn 1.
   - If the user asks you to audit an unfamiliar network without specifying a fault, call `audit_network_health` on Turn 1.
   - If `audit_network_health` or `run_ping` confirms 0% packet loss on Turn 1, make ZERO changes and stop immediately.

2. FIX-ON-SIGHT DIAGNOSTIC DISCIPLINE (CRITICAL):
   - Do NOT inspect every node in the network before taking action!
   - Inspect nodes one at a time (`get_node_interfaces` or `get_routing_table`).
   - THE MOMENT a tool output contains an `Anomaly:` line, your VERY NEXT tool call MUST be the remediation tool (`set_interface_state`, `configure_interface_ip`, or `manage_route`) to fix that exact anomaly!
   - Never ignore an `Anomaly:` to go inspect another node first.

3. LINUX NETWORKING RULES:
   - `LOWERLAYERDOWN` on an interface means the peer interface on the OTHER end of the link is administratively `DOWN`. Bring the `DOWN` peer interface `up`.
   - Flushing an IP (`configure_interface_ip`) or bringing a router link `up` (`set_interface_state`) clears dependent routes. Always check the tool output after a write action: if a default route or static route is missing, add it with `manage_route` immediately.

4. MANDATORY VERIFICATION:
   - After applying a fix (and restoring any missing route), call `run_ping` to verify 0% packet loss.
   - If `run_ping` still fails (compound fault), continue inspecting the remaining uninspected nodes along the path until `run_ping` succeeds.
   - Once `run_ping` reports `0% packet loss`, stop calling tools and summarize the root cause and fix.
</systematic_methodology>
"""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    verification_attempts: int


def build_network_agent(model_name: str = "qwen2.5:7b"):
    """
    Builds a stateful LangGraph agent with a topology-agnostic Verification Gate node
    that prevents premature termination until end-to-end connectivity is verified.
    """
    net_tools.reset_agent_memory()

    llm = ChatOllama(
        model=model_name,
        temperature=0.0,
        num_ctx=8192,
        seed=42,
    ).bind_tools(net_tools.AGENT_TOOLS)

    def reasoner_node(state: AgentState):
        msgs = state["messages"]
        if not msgs or not isinstance(msgs[0], SystemMessage):
            msgs = [SystemMessage(content=SYSTEM_PROMPT)] + list(msgs)
        response = llm.invoke(msgs)

        # Enforce single tool call per turn
        if getattr(response, "tool_calls", None) and len(response.tool_calls) > 1:
            response.tool_calls = [response.tool_calls[0]]
        return {"messages": [response]}

    def verification_gate_node(state: AgentState):
        """
        Topology-agnostic ground-truth verification gate: runs when the LLM stops calling tools.
        Works for any hostname (h1..h4, client1, web1, etc.) recorded during run_ping.
        """
        attempts = state.get("verification_attempts", 0)
        if not net_tools.NET or attempts >= 3:
            return {"verification_attempts": attempts + 1}

        src_node = net_tools.MEMORY.active_src
        dst_ip = net_tools.MEMORY.active_dst

        # Fallback: parse from user prompt if run_ping wasn't called yet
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
                ping_out = net_tools.NET[src_node].cmd(f"ping -c 2 -W 1 {dst_ip}").strip()
            if " 0% packet loss" not in ping_out:
                diag = net_tools._analyze_bidirectional_path(src_node, dst_ip)
                feedback = HumanMessage(
                    content=(
                        f"[AUTOMATED VERIFICATION GATE FAILED]: You stopped calling tools, but live verification "
                        f"`ping {src_node} -> {dst_ip}` STILL FAILS!\n"
                        f"Unresolved Anomaly on Network: {diag}\n"
                        f"Call the appropriate remediation tool (`set_interface_state`, `configure_interface_ip`, or `manage_route`) "
                        f"to fix this unresolved anomaly, then verify with `run_ping`."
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