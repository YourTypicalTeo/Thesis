import re
import sys
import warnings
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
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
   - If the user reports a specific failing pair (e.g., "h1 cannot reach 10.0.2.10"), call `run_ping` between them on Turn 1.
   - If the user asks you to inspect or verify an unfamiliar network without specifying a fault, call `get_topology_summary` or `audit_network_health` on Turn 1.
   - If `audit_network_health` or `run_ping` confirms 0% packet loss across the network on Turn 1, make ZERO changes and report that the network is healthy.

2. EVIDENCE-DRIVEN DIAGNOSIS:
   - Read the `[CROSS-LAYER PATH ANALYSIS]` and `[DIAGNOSTIC FINDING]` sections returned by tools.
   - Inspect only the specific node(s) flagged by the evidence (`get_node_interfaces` for L2/IP issues, `get_routing_table` for L3 routing issues).
   - Remember Linux `veth` semantics: `LOWERLAYERDOWN` on an interface means the OTHER end of that link is administratively `DOWN`. Never run `set_interface_state` on an interface that is already `UP` or `LOWERLAYERDOWN`.
   - Remember Linux kernel route flushing: Bringing a router interface `UP` or flushing an IP clears dependent static/default routes. Always inspect the routing table returned after `set_interface_state` or `configure_interface_ip` and re-add any missing route via `manage_route`.

3. ANTI-LOOP & PIVOT DISCIPLINE:
   - Check `[AGENT WORKING MEMORY]` at the bottom of every tool output.
   - Never repeat a tool call that returned `[ANTI-LOOP BLOCK]` or `[GUARDRAIL BLOCKED]`.
   - In multi-fault scenarios, fixing the first fault will change the `[CROSS-LAYER PATH ANALYSIS]` message on your next `run_ping`. Do NOT undo your first fix—proceed to fix the newly revealed downstream fault!

4. MANDATORY VERIFICATION:
   - After applying a fix (and restoring any flushed route), call `run_ping` (or `audit_network_health`) to verify 0% packet loss before finishing.
   - In your final response, clearly state: (a) Discovered Topology/Condition, (b) Root Cause(s) Identified, (c) Remediation Actions Taken, and (d) Verification Result.
</systematic_methodology>
"""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    verification_attempts: int


def build_network_agent(model_name: str = "qwen2.5:7b"):
    """
    Builds a stateful LangGraph agent with an automated Verification Gate node
    that prevents premature termination until connectivity is verified.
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

        # Enforce single tool call per turn so reasoning stays synchronized with live state
        if getattr(response, "tool_calls", None) and len(response.tool_calls) > 1:
            response.tool_calls = [response.tool_calls[0]]
        return {"messages": [response]}

    def verification_gate_node(state: AgentState):
        """
        Independent ground-truth verification gate: runs when the LLM stops calling tools.
        Ensures the issue is actually resolved before allowing the graph to reach END.
        """
        attempts = state.get("verification_attempts", 0)
        if not net_tools.NET or attempts >= 2:
            return {"verification_attempts": attempts + 1}

        # Find user prompt to see if a specific src/dst IP was requested
        user_text = ""
        for m in state["messages"]:
            if isinstance(m, HumanMessage):
                user_text = m.content
                break

        host_match = re.search(r"\b(h\d+)\b", user_text)
        ip_matches = re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", user_text)

        if host_match and len(ip_matches) >= 2:
            src_node = host_match.group(1)
            dst_ip = ip_matches[-1]
            if src_node in net_tools.NET:
                with net_tools.CMD_LOCK:
                    ping_out = net_tools.NET[src_node].cmd(f"ping -c 2 -W 1 {dst_ip}").strip()
                if " 0% packet loss" not in ping_out:
                    diag = net_tools._analyze_bidirectional_path(src_node, dst_ip)
                    feedback = HumanMessage(
                        content=(
                            f"[AUTOMATED VERIFICATION GATE FAILED]: You attempted to finish, but live verification "
                            f"`ping {src_node} -> {dst_ip}` STILL FAILS!\n"
                            f"Remaining Fault Analysis: {diag}\n"
                            f"Continue troubleshooting and resolve the remaining fault before stopping."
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