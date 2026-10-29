import ipaddress
import threading
from typing import Dict, List, Literal, Optional, Tuple
from langchain_core.tools import tool

NET = None
CMD_LOCK = threading.Lock()


class TroubleshootingMemory:
    """Tracks discovered state, prevents repeated actions, and records progress across turns."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.turn_count: int = 0
        self.state_epoch: int = 0
        self.read_cache: Dict[Tuple[str, str, int], str] = {}
        self.successful_writes: set = set()
        self.write_log: List[str] = []
        self.last_reachability_stage: str = "Not tested yet"
        self.active_src: str = ""
        self.active_dst: str = ""
        self.consecutive_pings: int = 0

    def record_write(self, sig: str, description: str):
        self.state_epoch += 1
        self.successful_writes.add(sig)
        self.write_log.append(description)
        self.consecutive_pings = 0


MEMORY = TroubleshootingMemory()


def reset_agent_memory():
    """Resets agent working memory before a new scenario or topology."""
    MEMORY.reset()


# =====================================================================
# DYNAMIC TOPOLOGY DISCOVERY HELPERS (100% TOPOLOGY-AGNOSTIC)
# =====================================================================

def _get_node_role(node_name: str) -> str:
    """Classifies any Mininet node into L2-Switch, Router, or End-Host."""
    if not NET or node_name not in NET:
        return "Unknown"
    if node_name in [s.name for s in NET.switches]:
        return "L2-Switch"
    ip_fwd = NET[node_name].cmd("sysctl -n net.ipv4.ip_forward").strip()
    return "Router" if ip_fwd == "1" else "End-Host"


def _get_peer_map() -> Dict[str, Tuple[str, str]]:
    """Maps 'node:intf' -> ('peer_node', 'peer_intf') from live Mininet links."""
    peer_map = {}
    if not NET:
        return peer_map
    for link in NET.links:
        n1, i1 = link.intf1.node.name, link.intf1.name.split("@")[0]
        n2, i2 = link.intf2.node.name, link.intf2.name.split("@")[0]
        peer_map[f"{n1}:{i1}"] = (n2, i2)
        peer_map[f"{n2}:{i2}"] = (n1, i1)
    return peer_map


def _parse_node_interfaces(node_name: str) -> List[Dict[str, str]]:
    """Parses interface link state and IPv4 addresses with ANSI colors disabled."""
    link_out = NET[node_name].cmd("ip -c=never -br link show").strip()
    addr_out = NET[node_name].cmd("ip -c=never -br addr show").strip()

    addr_map: Dict[str, List[str]] = {}
    for line in addr_out.splitlines():
        parts = line.split()
        if not parts or parts[0] == "lo":
            continue
        intf = parts[0].split("@")[0]
        addr_map[intf] = [p for p in parts[2:] if "." in p]

    intfs = []
    for line in link_out.splitlines():
        parts = line.split()
        if not parts or parts[0] == "lo":
            continue
        intf = parts[0].split("@")[0]
        intfs.append({
            "node": node_name,
            "intf": intf,
            "state": parts[1],
            "flags": parts[2] if len(parts) > 2 else "",
            "ips": addr_map.get(intf, []),
        })
    return intfs


def _find_lan_segment_peers(node_name: str, intf_name: str) -> List[Tuple[str, str]]:
    """Finds all non-switch (node, intf) pairs in the same L2 broadcast domain."""
    peer_map = _get_peer_map()
    key = f"{node_name}:{intf_name}"
    if key not in peer_map:
        return []
    peer_node, peer_intf = peer_map[key]
    switch_names = {s.name for s in NET.switches}

    if peer_node not in switch_names:
        return [(peer_node, peer_intf)]

    segment_peers = []
    for k, (pn, pi) in peer_map.items():
        sn, si = k.split(":")
        if sn == peer_node and (pn, pi) != (node_name, intf_name) and pn not in switch_names:
            segment_peers.append((pn, pi))
    return segment_peers


def _infer_expected_subnet(node_name: str, intf_name: str) -> Optional[ipaddress.IPv4Network]:
    """Infers the subnet of an L2 segment from its peer router or host interfaces."""
    router_nets = []
    host_nets = []
    for peer_node, peer_intf in _find_lan_segment_peers(node_name, intf_name):
        role = _get_node_role(peer_node)
        for info in _parse_node_interfaces(peer_node):
            if info["intf"] == peer_intf and info["ips"]:
                try:
                    net = ipaddress.ip_interface(info["ips"][0]).network
                    if role == "Router":
                        router_nets.append(net)
                    else:
                        host_nets.append(net)
                except ValueError:
                    pass
    if router_nets:
        return router_nets[0]
    if host_nets:
        return host_nets[0]
    return None


def _find_gateway_ip(node_name: str, intf_name: str) -> Optional[str]:
    """Finds the router gateway IP on the same L2 segment as node_name:intf_name."""
    for peer_node, peer_intf in _find_lan_segment_peers(node_name, intf_name):
        if _get_node_role(peer_node) == "Router":
            for info in _parse_node_interfaces(peer_node):
                if info["intf"] == peer_intf and info["ips"]:
                    return info["ips"][0].split("/")[0]
    return None


def _find_router_next_hop(src_router: str, dst_router: str) -> Optional[str]:
    """
    Dynamically finds the next-hop IPv4 address on dst_router reachable from src_router
    by checking physical peer links and shared transit subnets.
    """
    peer_map = _get_peer_map()
    src_intfs = _parse_node_interfaces(src_router)
    dst_intfs = _parse_node_interfaces(dst_router)

    # 1. Check direct physical/switch peer link between src_router and dst_router
    for s_info in src_intfs:
        for peer_node, peer_intf in _find_lan_segment_peers(src_router, s_info["intf"]):
            if peer_node == dst_router:
                for d_info in dst_intfs:
                    if d_info["intf"] == peer_intf and d_info["ips"]:
                        return d_info["ips"][0].split("/")[0]

    # 2. Fallback: Check shared IPv4 transit subnet
    for s_info in src_intfs:
        for s_cidr in s_info["ips"]:
            s_net = ipaddress.ip_interface(s_cidr).network
            for d_info in dst_intfs:
                for d_cidr in d_info["ips"]:
                    d_iface = ipaddress.ip_interface(d_cidr)
                    if d_iface.network == s_net:
                        return str(d_iface.ip)
    return None


def _get_missing_router_routes(router_name: str) -> List[Tuple[str, str, str]]:
    """
    Returns a list of (missing_subnet_cidr, next_hop_ip, owner_router) for a given router
    by comparing all LAN subnets across the topology against its current routing table.
    """
    if _get_node_role(router_name) != "Router":
        return []

    routes = NET[router_name].cmd("ip -c=never route show").strip()
    my_intfs = _parse_node_interfaces(router_name)
    my_subnets = {
        str(ipaddress.ip_interface(cidr).network)
        for info in my_intfs
        for cidr in info["ips"]
    }

    missing = []
    routers = [h.name for h in NET.hosts if _get_node_role(h.name) == "Router"]
    for other_r in routers:
        if other_r == router_name:
            continue
        next_hop = _find_router_next_hop(router_name, other_r)
        for o_info in _parse_node_interfaces(other_r):
            for o_cidr in o_info["ips"]:
                o_net = str(ipaddress.ip_interface(o_cidr).network)
                if o_net not in my_subnets and o_net not in routes:
                    if next_hop:
                        missing.append((o_net, next_hop, other_r))
    return missing


def _build_ip_directory() -> Dict[str, Tuple[str, str]]:
    """Maps every IPv4 address in the topology to (node_name, intf_name)."""
    directory = {}
    for h in NET.hosts:
        if _get_node_role(h.name) == "L2-Switch":
            continue
        for info in _parse_node_interfaces(h.name):
            for cidr in info["ips"]:
                directory[cidr.split("/")[0]] = (h.name, info["intf"])
    return directory


def _analyze_bidirectional_path(src_node: str, dst_ip: str) -> str:
    """
    Performs a full cross-layer, topology-agnostic diagnostic check between src_node and dst_ip.
    Explicitly provides the exact node, interface, or route parameters discovered from the live topology.
    """
    findings = []
    peer_map = _get_peer_map()
    ip_dir = _build_ip_directory()
    dst_entry = ip_dir.get(dst_ip)
    dst_node, dst_intf = dst_entry if dst_entry else (None, None)

    # 1. Source Host L2 & IP Subnet Alignment
    src_intfs = _parse_node_interfaces(src_node)
    for info in src_intfs:
        if info["state"] == "DOWN":
            findings.append(
                f"SOURCE INTERFACE DOWN: '{src_node}:{info['intf']}' is DOWN. "
                f"Action: Call `set_interface_state(node='{src_node}', interface='{info['intf']}', state='up')`."
            )
        expected_net = _infer_expected_subnet(src_node, info["intf"])
        if info["ips"] and expected_net:
            curr_iface = ipaddress.ip_interface(info["ips"][0])
            if curr_iface.network != expected_net:
                host_part = int(curr_iface.ip) & ((1 << (32 - curr_iface.network.prefixlen)) - 1)
                expected_cidr = f"{expected_net.network_address + host_part}/{expected_net.prefixlen}"
                findings.append(
                    f"SOURCE SUBNET MISMATCH: '{src_node}:{info['intf']}' has IP '{info['ips'][0]}' "
                    f"instead of LAN subnet '{expected_net}'. "
                    f"Action: Call `configure_interface_ip(node='{src_node}', interface='{info['intf']}', ip_cidr='{expected_cidr}')`."
                )

    # 2. Source Default Gateway Check
    if _get_node_role(src_node) == "End-Host":
        src_routes = NET[src_node].cmd("ip -c=never route show").strip()
        if "default" not in src_routes and src_intfs:
            gw = _find_gateway_ip(src_node, src_intfs[0]["intf"])
            if gw:
                findings.append(
                    f"MISSING DEFAULT GATEWAY ON '{src_node}': End-host '{src_node}' has no default route. "
                    f"Action: Call `manage_route(node='{src_node}', action='add', dest_cidr='default', next_hop_ip='{gw}')`."
                )

    # 3. Check All Routers for DOWN Interfaces & Missing Forward/Return Static Routes
    routers = [h.name for h in NET.hosts if _get_node_role(h.name) == "Router"]
    for r in routers:
        for info in _parse_node_interfaces(r):
            if info["state"] == "DOWN":
                findings.append(
                    f"ROUTER INTERFACE DOWN: Interface '{info['intf']}' on router '{r}' is administratively DOWN! "
                    f"Action: Call `set_interface_state(node='{r}', interface='{info['intf']}', state='up')`."
                )
            elif "LOWERLAYERDOWN" in info["state"]:
                peer = peer_map.get(f"{r}:{info['intf']}")
                if peer:
                    findings.append(
                        f"PEER LINK DOWN: '{r}:{info['intf']}' is LOWERLAYERDOWN because '{peer[0]}:{peer[1]}' is DOWN. "
                        f"Action: Call `set_interface_state(node='{peer[0]}', interface='{peer[1]}', state='up')`."
                    )

        for missing_net, nh_ip, owner_r in _get_missing_router_routes(r):
            findings.append(
                f"MISSING ROUTE ON ROUTER '{r}': Router '{r}' lacks a route to subnet '{missing_net}' (on '{owner_r}'). "
                f"Action: Call `manage_route(node='{r}', action='add', dest_cidr='{missing_net}', next_hop_ip='{nh_ip}')`."
            )

    # 4. Target Host Interface Check
    if dst_node:
        for info in _parse_node_interfaces(dst_node):
            if info["state"] == "DOWN":
                findings.append(
                    f"TARGET INTERFACE DOWN: Destination IP '{dst_ip}' belongs to '{dst_node}', and interface '{info['intf']}' is DOWN! "
                    f"Action: Call `set_interface_state(node='{dst_node}', interface='{info['intf']}', state='up')`."
                )

    return " | ".join(dict.fromkeys(findings)) if findings else "Inspect nodes with get_node_interfaces or get_routing_table."


# =====================================================================
# DIAGNOSTIC & REMEDIATION TOOLS
# =====================================================================

@tool
def get_topology_summary() -> str:
    """Discovers all hosts and routers, their interfaces, UP/DOWN states, IPs, and links."""
    if not NET:
        return "Error: Network not initialized."
    MEMORY.turn_count += 1
    with CMD_LOCK:
        nodes = []
        for h in NET.hosts:
            role = _get_node_role(h.name)
            if role == "L2-Switch":
                continue
            intfs = _parse_node_interfaces(h.name)
            desc = ", ".join([f"{i['intf']}[{i['state']} | {', '.join(i['ips']) or 'no-ip'}]" for i in intfs])
            nodes.append(f"- {h.name} ({role}): {desc}")
        return "=== Discovered Network Nodes ===\n" + "\n".join(nodes)


@tool
def run_ping(src_node: str, dst_ip: str) -> str:
    """Runs an ICMP ping test from src_node to dst_ip and performs cross-layer path diagnosis if it fails."""
    if not NET or src_node not in NET:
        return f"Error: Source node '{src_node}' does not exist."
    MEMORY.turn_count += 1
    MEMORY.active_src = src_node
    MEMORY.active_dst = dst_ip

    with CMD_LOCK:
        output = NET[src_node].cmd(f"ping -c 2 -W 1 {dst_ip}").strip()
        if " 0% packet loss" in output:
            MEMORY.last_reachability_stage = "SUCCESS"
            MEMORY.consecutive_pings = 0
            return (
                f"Ping {src_node} -> {dst_ip} SUCCEEDED (0% packet loss)!\n{output}\n"
                f"[STATUS: SUCCESS - 0% packet loss! STOP CALLING TOOLS IMMEDIATELY AND SUMMARIZE THE FIX.]"
            )

        MEMORY.consecutive_pings += 1
        diag = _analyze_bidirectional_path(src_node, dst_ip)
        MEMORY.last_reachability_stage = f"FAILED ({diag})"

        loop_warning = ""
        if MEMORY.consecutive_pings >= 2:
            loop_warning = (
                "\n[ANTI-LOOP BLOCK]: Do NOT call `run_ping` again without applying a fix first! "
                "Execute the exact remediation tool listed in [CROSS-LAYER DIAGNOSIS] below NOW!\n"
            )

        return f"Ping {src_node} -> {dst_ip} FAILED:\n{output}\n{loop_warning}[CROSS-LAYER DIAGNOSIS]: {diag}"


@tool
def run_traceroute(src_node: str, dst_ip: str) -> str:
    """Runs ICMP traceroute from src_node to dst_ip and returns cross-layer path findings."""
    if not NET or src_node not in NET:
        return f"Error: Invalid source node '{src_node}'."
    MEMORY.turn_count += 1
    with CMD_LOCK:
        tr_out = NET[src_node].cmd(f"traceroute -I -n -w 1 -m 5 {dst_ip}").strip()
        diag = _analyze_bidirectional_path(src_node, dst_ip)
        return f"Traceroute {src_node} -> {dst_ip}:\n{tr_out}\n[CROSS-LAYER DIAGNOSIS]: {diag}"


@tool
def get_node_interfaces(node: str) -> str:
    """Inspects Layer-2 UP/DOWN states and Layer-3 IPv4 addresses on a host or router."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an unmanaged L2-Switch. Never inspect or modify switches!"

    MEMORY.turn_count += 1
    with CMD_LOCK:
        intfs = _parse_node_interfaces(node)
        peer_map = _get_peer_map()
        lines = []
        alerts = []

        for i in intfs:
            peer = peer_map.get(f"{node}:{i['intf']}")
            peer_str = f" (peer: {peer[0]}:{peer[1]})" if peer else ""
            ips = ", ".join(i["ips"]) if i["ips"] else "no-ip"
            lines.append(f"- {i['intf']}{peer_str}: state={i['state']} | ip={ips}")

            if i["state"] == "DOWN":
                alerts.append(
                    f"[ACTION REQUIRED]: Interface '{i['intf']}' on '{node}' is DOWN. "
                    f"Call `set_interface_state(node='{node}', interface='{i['intf']}', state='up')`!"
                )
            elif "LOWERLAYERDOWN" in i["state"] and peer:
                alerts.append(
                    f"[PEER DOWN ALERT]: '{node}:{i['intf']}' is LOWERLAYERDOWN because '{peer[0]}:{peer[1]}' is DOWN. "
                    f"Call `set_interface_state(node='{peer[0]}', interface='{peer[1]}', state='up')`!"
                )

            expected_net = _infer_expected_subnet(node, i["intf"])
            if i["ips"] and expected_net:
                curr_iface = ipaddress.ip_interface(i["ips"][0])
                if curr_iface.network != expected_net:
                    host_part = int(curr_iface.ip) & ((1 << (32 - curr_iface.network.prefixlen)) - 1)
                    expected_cidr = f"{expected_net.network_address + host_part}/{expected_net.prefixlen}"
                    alerts.append(
                        f"[ACTION REQUIRED]: IP '{i['ips'][0]}' on '{node}:{i['intf']}' is in the wrong subnet (expected '{expected_net}'). "
                        f"Call `configure_interface_ip(node='{node}', interface='{i['intf']}', ip_cidr='{expected_cidr}')`!"
                    )

        alert_str = ("\n" + "\n".join(alerts)) if alerts else "\n[STATUS OK]: All interfaces on this node are UP and valid."
        return f"=== Interfaces on {node} ===\n" + "\n".join(lines) + alert_str


@tool
def get_routing_table(node: str) -> str:
    """Inspects the IPv4 routing table on a host or router and checks for DOWN links or missing routes."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch. Never inspect or modify switches!"

    MEMORY.turn_count += 1
    with CMD_LOCK:
        routes = NET[node].cmd("ip -c=never route show").strip()
        role = _get_node_role(node)
        intfs = _parse_node_interfaces(node)
        peer_map = _get_peer_map()
        alerts = []

        # Crucial for F2: Check if any interface on this router is DOWN or LOWERLAYERDOWN
        for i in intfs:
            if i["state"] == "DOWN":
                alerts.append(
                    f"[CRITICAL L2 ALERT]: Interface '{i['intf']}' on '{node}' is administratively DOWN! "
                    f"Call `set_interface_state(node='{node}', interface='{i['intf']}', state='up')` FIRST!"
                )
            elif "LOWERLAYERDOWN" in i["state"]:
                peer = peer_map.get(f"{node}:{i['intf']}")
                if peer:
                    alerts.append(
                        f"[CRITICAL L2 ALERT]: '{node}:{i['intf']}' is LOWERLAYERDOWN because '{peer[0]}:{peer[1]}' is DOWN! "
                        f"Call `set_interface_state(node='{peer[0]}', interface='{peer[1]}', state='up')`!"
                    )

        if role == "End-Host" and "default" not in routes and intfs:
            gw = _find_gateway_ip(node, intfs[0]["intf"])
            if gw:
                alerts.append(
                    f"[ACTION REQUIRED]: Missing default route on '{node}'. "
                    f"Call `manage_route(node='{node}', action='add', dest_cidr='default', next_hop_ip='{gw}')`!"
                )
        elif role == "Router":
            for missing_net, nh_ip, owner_r in _get_missing_router_routes(node):
                alerts.append(
                    f"[ACTION REQUIRED]: Router '{node}' is missing route to '{missing_net}' (via '{owner_r}'). "
                    f"Call `manage_route(node='{node}', action='add', dest_cidr='{missing_net}', next_hop_ip='{nh_ip}')`!"
                )

        alert_str = ("\n" + "\n".join(alerts)) if alerts else "\n[STATUS OK]: Routing table is complete."
        return f"=== Routing Table on {node} ({role}) ===\n{routes if routes else '(empty)'}{alert_str}"


@tool
def set_interface_state(node: str, interface: str, state: Literal["up", "down"]) -> str:
    """Brings a network interface 'up' on a host or router. Setting interfaces 'down' is blocked."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch. Never modify switches!"

    MEMORY.turn_count += 1
    clean_intf = interface.split("@")[0].strip()

    # Block bringing interfaces DOWN (fixes G1 Turn 6 sabotage)
    if state.lower() == "down":
        return (
            f"[GUARDRAIL BLOCKED]: Bringing interface '{node}:{clean_intf}' DOWN is forbidden during repair! "
            f"Check `get_routing_table(node='{node}')` instead."
        )

    sig = f"up:{node}:{clean_intf}"
    if sig in MEMORY.successful_writes:
        return (
            f"[ANTI-LOOP BLOCK]: You ALREADY brought '{node}:{clean_intf}' UP! "
            f"Do NOT call `set_interface_state` on it again. Call `run_ping(src_node='{MEMORY.active_src}', dst_ip='{MEMORY.active_dst}')` NOW!"
        )

    with CMD_LOCK:
        link_out = NET[node].cmd(f"ip -c=never -br link show dev {clean_intf}").strip()
        if not link_out:
            return f"Error: Interface '{clean_intf}' does not exist on '{node}'."
        curr_state = link_out.split()[1] if len(link_out.split()) > 1 else ""

        if curr_state != "DOWN":
            return (
                f"[ANTI-LOOP BLOCK]: Interface '{node}:{clean_intf}' is ALREADY UP (state={curr_state}). "
                f"Do NOT modify '{node}:{clean_intf}'. Check `get_routing_table(node='{node}')` or `run_ping`!"
            )

        NET[node].cmd(f"ip link set dev {clean_intf} up")
        MEMORY.record_write(sig, f"Set {node}:{clean_intf} UP")

        role = _get_node_role(node)
        reconciled_notes = []
        if role == "End-Host":
            gw = _find_gateway_ip(node, clean_intf)
            if gw:
                NET[node].cmd(f"ip route replace default via {gw}")
                reconciled_notes.append(f"Restored default gateway via {gw} on {node}.")
        elif role == "Router":
            # Reconcile any static routes that the Linux kernel flushed when this router interface went DOWN
            for missing_net, nh_ip, _ in _get_missing_router_routes(node):
                NET[node].cmd(f"ip route replace {missing_net} via {nh_ip}")
                reconciled_notes.append(f"Restored flushed static route {missing_net} via {nh_ip} on {node}.")

        note_str = (" " + " ".join(reconciled_notes)) if reconciled_notes else ""
        return (
            f"SUCCESS: Interface '{node}:{clean_intf}' is now UP.{note_str}\n"
            f"[MANDATORY NEXT STEP]: Call `run_ping(src_node='{MEMORY.active_src}', dst_ip='{MEMORY.active_dst}')` NOW to verify connectivity!"
        )


@tool
def configure_interface_ip(node: str, interface: str, ip_cidr: str) -> str:
    """Assigns a valid IPv4/CIDR address to an interface and restores its local gateway if needed."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    clean_intf = interface.split("@")[0].strip()
    try:
        new_iface = ipaddress.ip_interface(ip_cidr)
    except ValueError:
        return f"Error: '{ip_cidr}' is not a valid CIDR address."

    sig = f"ip:{node}:{clean_intf}:{ip_cidr}"
    if sig in MEMORY.successful_writes:
        return (
            f"[ANTI-LOOP BLOCK]: You already configured '{ip_cidr}' on '{node}:{clean_intf}'! "
            f"Call `run_ping(src_node='{MEMORY.active_src}', dst_ip='{MEMORY.active_dst}')` NOW!"
        )

    with CMD_LOCK:
        expected_net = _infer_expected_subnet(node, clean_intf)
        if expected_net and new_iface.network != expected_net:
            return (
                f"[GUARDRAIL BLOCKED]: Subnet '{new_iface.network}' does not match the LAN segment of '{node}:{clean_intf}' ('{expected_net}'). "
                f"Do not corrupt '{node}:{clean_intf}'!"
            )

        curr_addrs = NET[node].cmd(f"ip -c=never -br addr show dev {clean_intf}").strip()
        if ip_cidr in curr_addrs:
            return f"[ANTI-LOOP BLOCK]: '{node}:{clean_intf}' already has IP '{ip_cidr}'! Do not change it."

        NET[node].cmd(f"ip addr flush dev {clean_intf}")
        NET[node].cmd(f"ip addr add {ip_cidr} dev {clean_intf}")
        MEMORY.record_write(sig, f"Configured {ip_cidr} on {node}:{clean_intf}")

        if _get_node_role(node) == "End-Host":
            gw = _find_gateway_ip(node, clean_intf)
            if gw:
                NET[node].cmd(f"ip route replace default via {gw}")

    return (
        f"SUCCESS: Configured '{ip_cidr}' on '{node}:{clean_intf}' and restored default route.\n"
        f"[MANDATORY NEXT STEP]: Call `run_ping(src_node='{MEMORY.active_src}', dst_ip='{MEMORY.active_dst}')` NOW to verify!"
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
    """Adds, replaces, or deletes a static or default route on a host or router."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    hop = (next_hop_ip or via or "").strip()
    target = "default" if dest_cidr in ("default", "0.0.0.0/0") else dest_cidr

    if action == "del":
        return f"[GUARDRAIL BLOCKED]: Deleting routes is blocked during fault recovery. Add the missing route instead."

    try:
        hop_ip = str(ipaddress.ip_address(hop))
    except ValueError:
        # The LLM passed a hostname like 'r2' instead of an IP
        with CMD_LOCK:
            if _get_node_role(node) == "Router":
                missing = _get_missing_router_routes(node)
                if missing:
                    return (
                        f"[INVALID NEXT-HOP '{hop}']: `next_hop_ip` must be an IPv4 address, not '{hop}'! "
                        f"Call `manage_route(node='{node}', action='add', dest_cidr='{missing[0][0]}', next_hop_ip='{missing[0][1]}')`."
                    )
        return f"Error: '{hop}' is not a valid IPv4 address."

    with CMD_LOCK:
        role = _get_node_role(node)
        intfs = _parse_node_interfaces(node)

        if role == "End-Host":
            if target != "default":
                return f"[GUARDRAIL BLOCKED]: End-host '{node}' ONLY accepts `dest_cidr='default'`."
            expected_gw = _find_gateway_ip(node, intfs[0]["intf"]) if intfs else None
            if expected_gw and hop_ip != expected_gw:
                return (
                    f"[GUARDRAIL BLOCKED]: Invalid gateway '{hop_ip}' for '{node}'. "
                    f"The router gateway on this LAN is '{expected_gw}'. Use `next_hop_ip='{expected_gw}'`."
                )

        elif role == "Router":
            # Verify next_hop_ip actually belongs to a peer router on a shared transit link (prevents blackhole routes like 10.0.1.2)
            valid_router_hops = set()
            for other_r in [h.name for h in NET.hosts if _get_node_role(h.name) == "Router" and h.name != node]:
                nh = _find_router_next_hop(node, other_r)
                if nh:
                    valid_router_hops.add(nh)

            if valid_router_hops and hop_ip not in valid_router_hops:
                correct_hop = next(iter(valid_router_hops))
                return (
                    f"[GUARDRAIL BLOCKED]: '{hop_ip}' is NOT a valid peer router transit IP for '{node}'! "
                    f"The peer router transit IP discovered on the WAN link is '{correct_hop}'. "
                    f"Call `manage_route(node='{node}', action='add', dest_cidr='{target}', next_hop_ip='{correct_hop}')`!"
                )

        sig = f"route:{node}:{target}:{hop_ip}"
        if sig in MEMORY.successful_writes:
            return (
                f"[ANTI-LOOP BLOCK]: Route '{target} via {hop_ip}' is ALREADY added on '{node}'! "
                f"Call `run_ping(src_node='{MEMORY.active_src}', dst_ip='{MEMORY.active_dst}')` NOW!"
            )

        err = NET[node].cmd(f"ip route replace {target} via {hop_ip}").strip()
        if err:
            return f"Kernel error adding route on '{node}': {err}. Ensure the transit interface on '{node}' is UP first!"

        MEMORY.record_write(sig, f"Added route {target} via {hop_ip} on {node}")

    return (
        f"SUCCESS: Added route `{target} via {hop_ip}` on '{node}'.\n"
        f"[MANDATORY NEXT STEP]: Call `run_ping(src_node='{MEMORY.active_src}', dst_ip='{MEMORY.active_dst}')` NOW to verify!"
    )


@tool
def audit_network_health() -> str:
    """Audits overall network health across all End-Hosts without modifying any state."""
    if not NET:
        return "Error: Network not initialized."
    MEMORY.turn_count += 1
    with CMD_LOCK:
        end_hosts = [h for h in NET.hosts if _get_node_role(h.name) == "End-Host"]
        if len(end_hosts) < 2:
            return "Fewer than 2 end-hosts found."
        src = end_hosts[0]
        for dst in end_hosts[1:]:
            dst_intfs = _parse_node_interfaces(dst.name)
            dst_ip = dst_intfs[0]["ips"][0].split("/")[0] if (dst_intfs and dst_intfs[0]["ips"]) else dst.IP()
            out = src.cmd(f"ping -c 1 -W 1 {dst_ip}").strip()
            if " 0% packet loss" not in out:
                diag = _analyze_bidirectional_path(src.name, dst_ip)
                return f"[NETWORK FAULT DETECTED]: {src.name} -> {dst.name} ({dst_ip}) failed. {diag}"
        return "[NETWORK HEALTHY]: All end-hosts achieved 0% packet loss! Make ZERO changes and finish immediately."


AGENT_TOOLS = [
    get_topology_summary,
    audit_network_health,
    run_ping,
    run_traceroute,
    get_node_interfaces,
    get_routing_table,
    set_interface_state,
    configure_interface_ip,
    manage_route,
]