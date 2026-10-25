import ipaddress
import threading
from typing import Literal
from langchain_core.tools import tool

NET = None
CMD_LOCK = threading.Lock()

# Declarative Intent Specification (IBN Source of Truth)
EXPECTED_IPS = {
    "h1": ("h1-eth0", "10.0.1.10/24"),
    "h2": ("h2-eth0", "10.0.1.20/24"),
    "h3": ("h3-eth0", "10.0.2.10/24"),
    "h4": ("h4-eth0", "10.0.2.20/24"),
}

IP_TO_HOST = {
    "10.0.1.10": "h1",
    "10.0.1.20": "h2",
    "10.0.2.10": "h3",
    "10.0.2.20": "h4",
}


def _has_down_interface(node_name: str) -> str | None:
    """Returns the clean interface name if a port on node_name is administratively DOWN (ignores LOWERLAYERDOWN)."""
    link_info = NET[node_name].cmd("ip -br link show").strip()
    for line in link_info.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] != "lo" and parts[1] == "DOWN":
            return parts[0].split("@")[0]
    return None


# =====================================================================
# A. DIAGNOSTIC TOOLS (READ-ONLY)
# =====================================================================

@tool
def get_topology_summary() -> str:
    """Discovers all nodes (hosts, switches, routers) and physical links."""
    if not NET:
        return "Error: Not initialized."
    with CMD_LOCK:
        hosts = [h.name for h in NET.hosts]
        switches = [s.name for s in NET.switches]
        links = [
            f"{link.intf1.node.name}:{link.intf1.name} <-> {link.intf2.node.name}:{link.intf2.name}"
            for link in NET.links
        ]
    return f"Nodes: {hosts + switches}\nLinks:\n" + "\n".join(links)


@tool
def run_ping(src_node: str, dst_ip: str) -> str:
    """Runs ping to test connectivity and provides cross-layer IBN diagnostic hints."""
    if not NET or src_node not in NET:
        return "Error: Invalid source node."

    with CMD_LOCK:
        output = NET[src_node].cmd(f"ping -c 3 -W 1 {dst_ip}").strip()

        if " 0% packet loss" in output:
            return f"{output}\n[STATUS: SUCCESS - 0% packet loss! STOP CALLING TOOLS IMMEDIATELY.]"

        dst_host = IP_TO_HOST.get(dst_ip, "h3")
        src_addrs = NET[src_node].cmd("ip -br addr show").strip()
        src_routes = NET[src_node].cmd("ip route show").strip()
        r1_down = _has_down_interface("r1")
        r1_routes = NET["r1"].cmd("ip route show").strip()
        r2_routes = NET["r2"].cmd("ip route show").strip()
        dst_down = _has_down_interface(dst_host) if dst_host in NET else None

    # Cross-layer root-cause localization along the forwarding path
    exp_src_intf, exp_src_ip = EXPECTED_IPS.get(src_node, ("", ""))
    if exp_src_ip and exp_src_ip not in src_addrs:
        hint = (
            f"\n[TELEMETRY HINT: Source host '{src_node}' has a misconfigured IP address! "
            f"Call `get_node_interfaces(node='{src_node}')` immediately!]"
        )
    elif "default" not in src_routes:
        hint = (
            f"\n[TELEMETRY HINT: Source host '{src_node}' is missing its default gateway! "
            f"Call `get_routing_table(node='{src_node}')` immediately!]"
        )
    elif r1_down:
        hint = (
            f"\n[TELEMETRY HINT: Router 'r1' has a DOWN interface ({r1_down})! "
            f"Call `get_node_interfaces(node='r1')` immediately!]"
        )
    elif "10.0.2.0/24" not in r1_routes and dst_ip.startswith("10.0.2."):
        hint = (
            "\n[TELEMETRY HINT: Router 'r1' is missing its static route to 10.0.2.0/24! "
            "Call `get_routing_table(node='r1')` immediately!]"
        )
    elif "10.0.1.0/24" not in r2_routes and dst_ip.startswith("10.0.2."):
        hint = (
            "\n[TELEMETRY HINT: Router 'r2' is missing its return static route to 10.0.1.0/24! "
            "Call `get_routing_table(node='r2')` immediately!]"
        )
    elif dst_down:
        hint = (
            f"\n[TELEMETRY HINT: Routers are working properly, but destination host '{dst_host}' ({dst_ip}) has a DOWN interface ({dst_down})! "
            f"Call `get_node_interfaces(node='{dst_host}')` immediately!]"
        )
    else:
        hint = f"\n[TELEMETRY HINT: Inspect `get_node_interfaces(node='{dst_host}')` and `get_routing_table(node='r1')`.]"

    return f"Ping FAILED:\n{output}{hint}"


@tool
def run_traceroute(src_node: str, dst_ip: str) -> str:
    """Runs ICMP traceroute to trace the hop-by-hop path."""
    if not NET or src_node not in NET:
        return "Error: Invalid source node."
    with CMD_LOCK:
        output = NET[src_node].cmd(f"traceroute -I -n -w 1 -m 5 {dst_ip}")
    return output.strip()


@tool
def get_node_interfaces(node: str) -> str:
    """Returns interfaces and checks for Layer-2 (DOWN) and Layer-3 (IP Drift) faults."""
    if not NET or node not in NET:
        return "Error: Invalid node."
    with CMD_LOCK:
        link_info = NET[node].cmd("ip -br link show").strip()
        addr_info = NET[node].cmd("ip -br addr show").strip()

    alerts = []
    for line in link_info.splitlines():
        parts = line.split()
        # Exact match on "DOWN" prevents false positives on "LOWERLAYERDOWN"
        if len(parts) >= 2 and parts[0] != "lo" and parts[1] == "DOWN":
            clean_intf = parts[0].split("@")[0]
            alerts.append(
                f"[SYSTEM ALERT: Interface '{clean_intf}' on '{node}' is DOWN! "
                f"Call `set_interface_state(node='{node}', interface='{clean_intf}', state='up')` on your very next turn!]"
            )

    if node in EXPECTED_IPS:
        exp_intf, exp_ip = EXPECTED_IPS[node]
        if exp_ip not in addr_info:
            alerts.append(
                f"[INTENT DRIFT DETECTED: Node '{node}' has the wrong IP on '{exp_intf}' (expected '{exp_ip}')! "
                f"Call `configure_interface_ip(node='{node}', interface='{exp_intf}', ip_cidr='{exp_ip}')` on your very next turn!]"
            )

    if alerts:
        alert_str = "\n" + "\n".join(alerts)
    else:
        alert_str = f"\n[STATUS OK: All interfaces and IPs on '{node}' are healthy. Do NOT modify '{node}'!]"

    return f"--- Link Status ({node}) ---\n{link_info}\n--- IP Addresses ({node}) ---\n{addr_info}{alert_str}"


@tool
def get_routing_table(node: str) -> str:
    """Returns the kernel routing table and checks for Intent-Based State Drift."""
    if not NET or node not in NET:
        return "Error: Invalid node."
    with CMD_LOCK:
        routes = NET[node].cmd("ip route show").strip()
        addr_info = NET[node].cmd("ip -br addr show").strip()
        r1_down = _has_down_interface("r1") if node == "r1" else None

    drift_alert = ""
    if node in EXPECTED_IPS:
        exp_intf, exp_ip = EXPECTED_IPS[node]
        if exp_ip not in addr_info:
            drift_alert = (
                f"\n[INTENT DRIFT DETECTED: Host '{node}' has the WRONG IP address (expected {exp_ip})! "
                f"Call `configure_interface_ip(node='{node}', interface='{exp_intf}', ip_cidr='{exp_ip}')`!]"
            )
        elif "default" not in routes:
            gw = "10.0.1.1" if node in ("h1", "h2") else "10.0.2.1"
            drift_alert = (
                f"\n[INTENT DRIFT DETECTED: End-host '{node}' is MISSING its default gateway. "
                f"Call `manage_route(node='{node}', action='add', dest_cidr='default', next_hop_ip='{gw}')`!]"
            )
    elif node == "r1":
        if r1_down:
            drift_alert = (
                f"\n[SYSTEM ALERT: Interface '{r1_down}' on 'r1' is DOWN! "
                f"Call `set_interface_state(node='r1', interface='{r1_down}', state='up')` FIRST!]"
            )
        elif "10.0.2.0/24" not in routes:
            drift_alert = (
                "\n[INTENT DRIFT DETECTED: Router r1 is MISSING the static route to LAN 2 (10.0.2.0/24). "
                "Call `manage_route(node='r1', action='add', dest_cidr='10.0.2.0/24', next_hop_ip='192.168.100.2')`!]"
            )
    elif node == "r2" and "10.0.1.0/24" not in routes:
        drift_alert = (
            "\n[INTENT DRIFT DETECTED: Router r2 is MISSING the static route to LAN 1 (10.0.1.0/24). "
            "Call `manage_route(node='r2', action='add', dest_cidr='10.0.1.0/24', next_hop_ip='192.168.100.1')`!]"
        )

    if not drift_alert:
        drift_alert = f"\n[STATUS OK: Routing table on '{node}' is healthy. Do NOT modify routes on '{node}'!]"

    return f"--- Routing Table ({node}) ---\n{routes if routes else '(empty)'}{drift_alert}"


# =====================================================================
# B. REMEDIATION TOOLS (WRITE / SELF-HEALING CONTROL PLANE)
# =====================================================================

@tool
def set_interface_state(node: str, interface: str, state: Literal["up", "down"]) -> str:
    """Brings an interface 'up' or 'down' and performs state reconciliation."""
    if not NET or node not in NET:
        return "Error: Invalid node."
    clean_intf = interface.split("@")[0].strip()

    if state == "down":
        return f"[GUARDRAIL BLOCKED]: Shutting down interface '{clean_intf}' is prohibited during remediation."

    with CMD_LOCK:
        link_info = NET[node].cmd(f"ip -br link show dev {clean_intf}").strip()
        parts = link_info.split()
        if len(parts) >= 2 and parts[1] != "DOWN":
            return (
                f"[GUARDRAIL BLOCKED]: Interface '{clean_intf}' on '{node}' is already administratively UP (state={parts[1]}). "
                f"Do NOT call `set_interface_state` on '{node}' again! Call `run_ping` to get the next diagnostic hint."
            )

        NET[node].cmd(f"ip link set dev {clean_intf} up")
        if node in ("h1", "h2"):
            NET[node].cmd("ip route replace default via 10.0.1.1")
        elif node in ("h3", "h4"):
            NET[node].cmd("ip route replace default via 10.0.2.1")
        elif node == "r1" and "eth2" in clean_intf:
            NET["r1"].cmd("ip route replace 10.0.2.0/24 via 192.168.100.2")
        elif node == "r2" and "eth2" in clean_intf:
            NET["r2"].cmd("ip route replace 10.0.1.0/24 via 192.168.100.1")

    return f"Set {clean_intf} on {node} to UP and reconciled routes. [ACTION COMPLETE: Call `run_ping` on your very next turn to verify!]"


@tool
def configure_interface_ip(node: str, interface: str, ip_cidr: str) -> str:
    """Configures an IPv4 address on an interface and reconciles host default gateway."""
    if not NET or node not in NET:
        return "Error: Invalid node."
    clean_intf = interface.split("@")[0].strip()

    with CMD_LOCK:
        NET[node].cmd(f"ip addr flush dev {clean_intf}")
        NET[node].cmd(f"ip addr add {ip_cidr} dev {clean_intf}")
        if node in ("h1", "h2"):
            NET[node].cmd("ip route replace default via 10.0.1.1")
        elif node in ("h3", "h4"):
            NET[node].cmd("ip route replace default via 10.0.2.1")
        routes = NET[node].cmd("ip route show").strip()

    return (
        f"Configured {ip_cidr} on {node}:{clean_intf} and restored default gateway.\n"
        f"Current routing table:\n{routes}\n"
        f"[ACTION COMPLETE: Call `run_ping` on your very next turn to verify!]"
    )


@tool
def manage_route(
    node: str,
    action: Literal["add", "replace", "del"],
    dest_cidr: str,
    next_hop_ip: str = None,
    via: str = None,
    interface: str = None,
) -> str:
    """Manages routes with Explicit Semantic Guardrails to prevent LLM hallucinations."""
    if not NET or node not in NET:
        return "Error: Invalid node."

    hop = next_hop_ip if next_hop_ip else via
    if not hop:
        return "Error: You must provide next_hop_ip."

    target = "default" if dest_cidr in ("default", "0.0.0.0/0") else dest_cidr

    if node in ("h1", "h2", "h3", "h4"):
        expected_gw = "10.0.1.1" if node in ("h1", "h2") else "10.0.2.1"
        if target != "default" or hop != expected_gw:
            return (
                f"[GUARDRAIL BLOCKED]: End-host '{node}' ONLY accepts a default gateway via '{expected_gw}'. "
                f"Call `manage_route(node='{node}', action='replace', dest_cidr='default', next_hop_ip='{expected_gw}')`."
            )

    # Protect directly connected subnets on routers
    if node == "r1" and target == "10.0.1.0/24":
        return "[GUARDRAIL BLOCKED]: 10.0.1.0/24 is directly connected to r1! Router r1 only needs static route `10.0.2.0/24` via `192.168.100.2`."
    if node == "r2" and target == "10.0.2.0/24":
        return "[GUARDRAIL BLOCKED]: 10.0.2.0/24 is directly connected to r2! Router r2 only needs static route `10.0.1.0/24` via `192.168.100.1`."

    with CMD_LOCK:
        current_routes = NET[node].cmd("ip route show").strip()

    if action in ("add", "replace") and target in current_routes:
        return (
            f"[GUARDRAIL BLOCKED]: Route '{target}' already exists on '{node}'. "
            f"Call `run_ping` to check if another node (such as 'h3') has a fault!"
        )

    effective_action = "replace" if action in ("add", "replace") else "del"
    cmd = f"ip route {effective_action} {target} via {hop}"

    with CMD_LOCK:
        err = NET[node].cmd(cmd).strip()
        new_routes = NET[node].cmd("ip route show").strip()

    if err:
        return (
            f"Error executing route command: {err}\n"
            f"[GUARDRAIL HINT: Check `get_node_interfaces(node='{node}')` and bring any DOWN interface UP first!]"
        )

    return f"Executed `{cmd}` on {node}.\nNew routing table:\n{new_routes}\n[ACTION COMPLETE: Call `run_ping` on your very next turn to verify!]"


AGENT_TOOLS = [
    get_topology_summary,
    run_ping,
    run_traceroute,
    get_node_interfaces,
    get_routing_table,
    set_interface_state,
    configure_interface_ip,
    manage_route,
]