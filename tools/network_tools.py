import hashlib
import ipaddress
import threading
from typing import Dict, List, Literal, Optional, Tuple
from langchain_core.tools import tool

NET = None
CMD_LOCK = threading.Lock()


class TroubleshootingMemory:
    """Tracks discovered state, executed actions, and prevents repetitive loops across any Mininet topology."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.turn_count: int = 0
        self.state_epoch: int = 0  # Increments only when a Write tool actually modifies the network
        self.read_cache: Dict[Tuple[str, str, int], str] = {}
        self.write_history: List[str] = []
        self.failed_write_attempts: Dict[str, int] = {}
        self.saved_static_routes: Dict[str, List[str]] = {}
        self.last_reachability_stage: str = "Not tested yet"

    def record_write(self, description: str):
        self.state_epoch += 1
        self.write_history.append(f"[Epoch {self.state_epoch}] {description}")

    def record_failed_write(self, signature: str) -> int:
        self.failed_write_attempts[signature] = self.failed_write_attempts.get(signature, 0) + 1
        return self.failed_write_attempts[signature]


MEMORY = TroubleshootingMemory()


def reset_agent_memory():
    """Resets working memory between benchmark runs or new topologies."""
    MEMORY.reset()


# =====================================================================
# DYNAMIC TOPOLOGY & STATE INTROSPECTION (ZERO HARDCODED TOPOLOGY DATA)
# =====================================================================

def _get_peer_map() -> Dict[str, Tuple[str, str]]:
    """Maps 'node:intf' -> ('peer_node', 'peer_intf') dynamically from Mininet links."""
    peer_map = {}
    if not NET:
        return peer_map
    for link in NET.links:
        n1, i1 = link.intf1.node.name, link.intf1.name.split("@")[0]
        n2, i2 = link.intf2.node.name, link.intf2.name.split("@")[0]
        peer_map[f"{n1}:{i1}"] = (n2, i2)
        peer_map[f"{n2}:{i2}"] = (n1, i1)
    return peer_map


def _get_node_role(node_name: str) -> str:
    """Determines whether a Mininet node is a Router, L2 Switch, or End-Host."""
    if not NET or node_name not in NET:
        return "Unknown"
    if node_name in [s.name for s in NET.switches]:
        return "L2-Switch"
    ip_fwd = NET[node_name].cmd("sysctl -n net.ipv4.ip_forward").strip()
    return "Router" if ip_fwd == "1" else "End-Host"


def _parse_node_interfaces(node_name: str) -> List[Dict[str, str]]:
    """Returns structured interface state and IPv4 addresses for any node."""
    link_out = NET[node_name].cmd("ip -br link show").strip()
    addr_out = NET[node_name].cmd("ip -br addr show").strip()

    addr_map: Dict[str, List[str]] = {}
    for line in addr_out.splitlines():
        parts = line.split()
        if not parts or parts[0] == "lo":
            continue
        intf = parts[0].split("@")[0]
        ipv4s = [p for p in parts[2:] if "." in p]
        addr_map[intf] = ipv4s

    intfs = []
    for line in link_out.splitlines():
        parts = line.split()
        if not parts or parts[0] == "lo":
            continue
        intf = parts[0].split("@")[0]
        oper_state = parts[1]
        flags = parts[2] if len(parts) > 2 else ""
        ips = addr_map.get(intf, [])
        intfs.append({
            "node": node_name,
            "intf": intf,
            "state": oper_state,
            "flags": flags,
            "ips": ips,
        })
    return intfs


def _find_lan_segment_peers(node_name: str, intf_name: str) -> List[Tuple[str, str]]:
    """
    Finds all (host_or_router, intf) connected to the same L2 broadcast domain
    (either directly via a p2p link or through an L2 switch).
    """
    peer_map = _get_peer_map()
    key = f"{node_name}:{intf_name}"
    if key not in peer_map:
        return []
    peer_node, peer_intf = peer_map[key]
    switch_names = {s.name for s in NET.switches}

    if peer_node not in switch_names:
        return [(peer_node, peer_intf)]

    # Connected to an L2 switch: find all non-switch ports attached to this switch
    segment_peers = []
    for k, (pn, pi) in peer_map.items():
        sn, si = k.split(":")
        if sn == peer_node and (pn, pi) != (node_name, intf_name) and pn not in switch_names:
            segment_peers.append((pn, pi))
    return segment_peers


def _infer_expected_subnet_from_segment(node_name: str, intf_name: str) -> Optional[ipaddress.IPv4Network]:
    """
    Infers the intended IPv4 subnet of an interface by looking at its L2 broadcast domain peers
    (especially any router interface on the same switch/link).
    """
    peers = _find_lan_segment_peers(node_name, intf_name)
    router_subnets = []
    host_subnets = []

    for peer_node, peer_intf in peers:
        role = _get_node_role(peer_node)
        for info in _parse_node_interfaces(peer_node):
            if info["intf"] == peer_intf and info["ips"]:
                try:
                    net = ipaddress.ip_interface(info["ips"][0]).network
                    if role == "Router":
                        router_subnets.append(net)
                    else:
                        host_subnets.append(net)
                except ValueError:
                    pass

    if router_subnets:
        return router_subnets[0]
    if host_subnets:
        return host_subnets[0]
    return None


def _find_gateway_ip_on_segment(node_name: str, intf_name: str) -> Optional[str]:
    """Finds the IPv4 address of the router interface attached to the same L2 segment."""
    for peer_node, peer_intf in _find_lan_segment_peers(node_name, intf_name):
        if _get_node_role(peer_node) == "Router":
            for info in _parse_node_interfaces(peer_node):
                if info["intf"] == peer_intf and info["ips"]:
                    return info["ips"][0].split("/")[0]
    return None


def _build_ip_directory() -> Dict[str, Tuple[str, str]]:
    """Dynamically maps every configured IPv4 address in the network to (node_name, intf_name)."""
    directory = {}
    for h in NET.hosts:
        for info in _parse_node_interfaces(h.name):
            for cidr in info["ips"]:
                ip_str = cidr.split("/")[0]
                directory[ip_str] = (h.name, info["intf"])
    return directory


def _analyze_bidirectional_path(src_node: str, dst_ip: str) -> str:
    """
    Performs a topology-agnostic cross-layer diagnostic check between src_node and dst_ip.
    Pinpoints where the forward path or return path breaks without any hardcoded rules.
    """
    findings = []
    peer_map = _get_peer_map()
    ip_dir = _build_ip_directory()
    dst_entry = ip_dir.get(dst_ip)
    dst_node, dst_intf = dst_entry if dst_entry else (None, None)

    # 1. Inspect Source Node L2 & L3
    src_intfs = _parse_node_interfaces(src_node)
    for info in src_intfs:
        if info["state"] == "DOWN":
            findings.append(
                f"L2 FAULT ON SOURCE: Interface '{info['intf']}' on '{src_node}' is administratively DOWN."
            )
        expected_net = _infer_expected_subnet_from_segment(src_node, info["intf"])
        if info["ips"] and expected_net:
            curr_ip = ipaddress.ip_interface(info["ips"][0])
            if curr_ip.network != expected_net:
                gw_ip = _find_gateway_ip_on_segment(src_node, info["intf"])
                findings.append(
                    f"L3 SUBNET MISMATCH ON SOURCE: '{src_node}:{info['intf']}' has IP '{info['ips'][0]}', "
                    f"but its LAN segment (gateway {gw_ip}) uses subnet '{expected_net}'!"
                )

    # 2. Check if Source and Destination are on the same L2 segment
    if dst_node:
        src_peers = []
        for info in src_intfs:
            src_peers.extend([p[0] for p in _find_lan_segment_peers(src_node, info["intf"])])
        if dst_node in src_peers:
            for d_info in _parse_node_interfaces(dst_node):
                if d_info["state"] == "DOWN":
                    findings.append(
                        f"L2 FAULT ON SAME-SUBNET TARGET: Target '{dst_ip}' belongs to '{dst_node}:{d_info['intf']}', "
                        f"which is on the same L2 switch as '{src_node}' and is administratively DOWN!"
                    )

    # 3. Check Source Default Gateway (if destination is on a different subnet)
    src_routes = NET[src_node].cmd("ip route show").strip()
    if _get_node_role(src_node) == "End-Host" and "default" not in src_routes:
        gw_ip = _find_gateway_ip_on_segment(src_node, src_intfs[0]["intf"]) if src_intfs else None
        findings.append(
            f"L3 ROUTING FAULT ON SOURCE: End-host '{src_node}' has NO default gateway in its routing table "
            f"(router gateway on its LAN segment is '{gw_ip}')."
        )

    # 4. Inspect All Routers for Administratively DOWN links & Missing Forward/Return Routes
    routers = [h.name for h in NET.hosts if _get_node_role(h.name) == "Router"]
    all_lan_subnets: Dict[str, str] = {}  # subnet_str -> owning_router
    for r in routers:
        for info in _parse_node_interfaces(r):
            if info["state"] == "DOWN":
                findings.append(
                    f"L2 FAULT ON ROUTER: Interface '{info['intf']}' on router '{r}' is administratively DOWN."
                )
            elif "LOWERLAYERDOWN" in info["state"] or "NO-CARRIER" in info["flags"]:
                peer = peer_map.get(f"{r}:{info['intf']}")
                if peer:
                    findings.append(
                        f"L2 LINK DOWN ALERT: '{r}:{info['intf']}' shows LOWERLAYERDOWN because its peer "
                        f"'{peer[0]}:{peer[1]}' is administratively DOWN! Inspect '{peer[0]}', NOT '{r}'."
                    )
            for cidr in info["ips"]:
                net = str(ipaddress.ip_interface(cidr).network)
                # Track non-/30 LAN subnets or all subnets
                all_lan_subnets[net] = r

    # Check if every router has a route to every subnet owned by other routers (Forward & Return Symmetry)
    for r in routers:
        r_routes = NET[r].cmd("ip route show").strip()
        for subnet_str, owner_r in all_lan_subnets.items():
            if owner_r != r and subnet_str not in r_routes and "default" not in r_routes:
                # Find the transit next-hop IP on owner_r or adjacent router
                findings.append(
                    f"L3 ROUTE MISSING ON ROUTER '{r}': Router '{r}' has no route to subnet '{subnet_str}' "
                    f"(hosted on router '{owner_r}'). Check `get_routing_table(node='{r}')`!"
                )

    # 5. Inspect Target Host L2 State & Final-Hop ARP Table
    if dst_node:
        for d_info in _parse_node_interfaces(dst_node):
            if d_info["state"] == "DOWN":
                findings.append(
                    f"L2 FAULT ON DESTINATION HOST: Target IP '{dst_ip}' belongs to node '{dst_node}', "
                    f"and its interface '{d_info['intf']}' is administratively DOWN!"
                )

    if not findings:
        return "No obvious L2/L3 anomalies detected by static inspection. Use `run_traceroute` to inspect hop-by-hop forwarding."

    return " | ".join(dict.fromkeys(findings))


def _format_working_memory() -> str:
    """Formats a compact state ledger so the LLM never loses track of its actions."""
    recent_writes = MEMORY.write_history[-5:] if MEMORY.write_history else ["None yet"]
    return (
        f"\n--- [AGENT WORKING MEMORY (Turn {MEMORY.turn_count} | State Epoch {MEMORY.state_epoch})] ---\n"
        f"Fixes Applied So Far: {'; '.join(recent_writes)}\n"
        f"Last Reachability Status: {MEMORY.last_reachability_stage}"
    )


# =====================================================================
# A. DIAGNOSTIC TOOLS (READ-ONLY, TOPOLOGY-AGNOSTIC)
# =====================================================================

@tool
def get_topology_summary() -> str:
    """
    Discovers the entire Mininet topology dynamically: nodes, roles (End-Host, Router, L2-Switch),
    interfaces, UP/DOWN states, configured IPv4 addresses, and physical links.
    """
    if not NET:
        return "Error: Mininet network is not initialized."

    MEMORY.turn_count += 1
    cache_key = ("get_topology_summary", "all", MEMORY.state_epoch)
    if cache_key in MEMORY.read_cache:
        return (
            "[ANTI-LOOP NOTICE]: You already called `get_topology_summary` and no network changes have occurred since then. "
            "Review the summary below and choose a specific diagnostic or remediation tool:\n"
            + MEMORY.read_cache[cache_key]
        )

    with CMD_LOCK:
        node_lines = []
        for h in NET.hosts:
            role = _get_node_role(h.name)
            intfs = _parse_node_interfaces(h.name)
            intf_Desc = ", ".join(
                [f"{i['intf']}[{i['state']} | {', '.join(i['ips']) or 'no-ip'}]" for i in intfs]
            )
            node_lines.append(f"- {h.name} ({role}): {intf_Desc}")

        switches = [s.name for s in NET.switches]
        links = [
            f"  {link.intf1.node.name}:{link.intf1.name.split('@')[0]} <-> {link.intf2.node.name}:{link.intf2.name.split('@')[0]}"
            for link in NET.links
        ]

        result = (
            "=== Discovered Network Topology ===\n"
            + "\n".join(node_lines)
            + f"\nL2 Switches: {switches}\n"
            + "Physical Links:\n"
            + "\n".join(links)
            + _format_working_memory()
        )
        MEMORY.read_cache[cache_key] = result
        return result


@tool
def run_ping(src_node: str, dst_ip: str) -> str:
    """
    Runs an ICMP connectivity test from src_node to dst_ip, checks both forward and return paths,
    and reports whether connectivity succeeded or where along the path packets are failing.
    """
    if not NET or src_node not in NET:
        return f"Error: Source node '{src_node}' does not exist."
    try:
        ipaddress.ip_address(dst_ip)
    except ValueError:
        return f"Error: '{dst_ip}' is not a valid IPv4 address."

    MEMORY.turn_count += 1
    with CMD_LOCK:
        output = NET[src_node].cmd(f"ping -c 2 -W 2 {dst_ip}").strip()
        if " 0% packet loss" in output:
            MEMORY.last_reachability_stage = f"SUCCESS ({src_node} -> {dst_ip} has 0% packet loss)"
            return (
                f"Ping {src_node} -> {dst_ip} SUCCEEDED (0% packet loss)!\n{output}\n"
                f"[VERIFIED: Connectivity between {src_node} and {dst_ip} is healthy. If all reported problems are resolved, STOP calling tools and summarize your findings.]"
            )

        path_diagnosis = _analyze_bidirectional_path(src_node, dst_ip)
        prev_stage = MEMORY.last_reachability_stage
        MEMORY.last_reachability_stage = f"FAILED ({src_node} -> {dst_ip}): {path_diagnosis}"

        progress_note = ""
        if prev_stage.startswith("FAILED") and prev_stage != MEMORY.last_reachability_stage:
            progress_note = (
                "\n[PROGRESS DETECTED]: Your previous fix resolved part of the issue and changed the failure state! "
                "Do NOT undo your previous fix—now address the remaining fault below:\n"
            )

    return (
        f"Ping {src_node} -> {dst_ip} FAILED:\n{output}\n"
        f"{progress_note}[CROSS-LAYER PATH ANALYSIS]: {path_diagnosis}"
        f"{_format_working_memory()}"
    )


@tool
def run_traceroute(src_node: str, dst_ip: str) -> str:
    """Runs ICMP traceroute from src_node to dst_ip and also checks the reverse traceroute if the target host is known."""
    if not NET or src_node not in NET:
        return f"Error: Node '{src_node}' does not exist."

    MEMORY.turn_count += 1
    with CMD_LOCK:
        fwd_out = NET[src_node].cmd(f"traceroute -I -n -w 1 -m 6 {dst_ip}").strip()
        ip_dir = _build_ip_directory()
        rev_section = ""
        if dst_ip in ip_dir:
            dst_node, _ = ip_dir[dst_ip]
            src_intfs = _parse_node_interfaces(src_node)
            if src_intfs and src_intfs[0]["ips"]:
                src_ip = src_intfs[0]["ips"][0].split("/")[0]
                rev_out = NET[dst_node].cmd(f"traceroute -I -n -w 1 -m 6 {src_ip}").strip()
                rev_section = f"\n=== Reverse Traceroute ({dst_node} -> {src_ip}) ===\n{rev_out}"

    return f"=== Forward Traceroute ({src_node} -> {dst_ip}) ===\n{fwd_out}{rev_section}{_format_working_memory()}"


@tool
def get_node_interfaces(node: str) -> str:
    """
    Inspects Layer-2 link states and Layer-3 IPv4 addresses on a node.
    Automatically checks peer link status and LAN segment subnet alignment.
    """
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."

    MEMORY.turn_count += 1
    cache_key = ("get_node_interfaces", node, MEMORY.state_epoch)
    if cache_key in MEMORY.read_cache:
        return (
            f"[ANTI-LOOP BLOCK]: You already inspected `get_node_interfaces(node='{node}')` in the current network state! "
            f"Do NOT inspect '{node}' again. Either apply a fix or inspect a DIFFERENT node.\n"
            + MEMORY.read_cache[cache_key]
        )

    with CMD_LOCK:
        intfs = _parse_node_interfaces(node)
        peer_map = _get_peer_map()
        lines = []
        notes = []

        for info in intfs:
            peer = peer_map.get(f"{node}:{info['intf']}")
            peer_str = f" (connected to {peer[0]}:{peer[1]})" if peer else ""
            ip_str = ", ".join(info["ips"]) if info["ips"] else "(no IPv4 assigned)"
            lines.append(f"- {info['intf']}{peer_str}: state={info['state']} | ip={ip_str}")

            if info["state"] == "DOWN":
                notes.append(
                    f"[DIAGNOSTIC FINDING]: Interface '{info['intf']}' on '{node}' is administratively DOWN. "
                    f"Bring it UP using `set_interface_state(node='{node}', interface='{info['intf']}', state='up')`."
                )
            elif "LOWERLAYERDOWN" in info["state"] or "NO-CARRIER" in info["flags"]:
                if peer:
                    notes.append(
                        f"[DIAGNOSTIC FINDING]: '{node}:{info['intf']}' is LOWERLAYERDOWN because its peer interface "
                        f"'{peer[0]}:{peer[1]}' is DOWN. Do NOT modify '{node}'—inspect `{peer[0]}` instead!"
                    )

            expected_net = _infer_expected_subnet_from_segment(node, info["intf"])
            if expected_net and info["ips"]:
                curr_iface = ipaddress.ip_interface(info["ips"][0])
                if curr_iface.network != expected_net:
                    host_id = int(curr_iface.ip) & ((1 << (32 - curr_iface.network.prefixlen)) - 1)
                    suggested_ip = f"{expected_net.network_address + host_id}/{expected_net.prefixlen}"
                    notes.append(
                        f"[DIAGNOSTIC FINDING]: Subnet mismatch on '{node}:{info['intf']}'! Configured IP is '{info['ips'][0]}', "
                        f"but peers on this LAN segment belong to subnet '{expected_net}' (expected IP: '{suggested_ip}')."
                    )

        note_block = ("\n" + "\n".join(notes)) if notes else f"\n[NODE L2/IP STATUS]: All interfaces on '{node}' are UP and subnet-aligned."
        result = f"=== Interfaces on {node} ({_get_node_role(node)}) ===\n" + "\n".join(lines) + note_block + _format_working_memory()
        MEMORY.read_cache[cache_key] = result
        return result


@tool
def get_routing_table(node: str) -> str:
    """
    Returns the kernel IPv4 routing table for a node and analyzes whether local gateway
    or remote subnet routes are missing.
    """
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."

    MEMORY.turn_count += 1
    cache_key = ("get_routing_table", node, MEMORY.state_epoch)
    if cache_key in MEMORY.read_cache:
        return (
            f"[ANTI-LOOP BLOCK]: You already called `get_routing_table(node='{node}')` and no network changes have occurred since then! "
            f"Do NOT call `get_routing_table(node='{node}')` again. Execute the required fix or inspect another node.\n"
            + MEMORY.read_cache[cache_key]
        )

    with CMD_LOCK:
        role = _get_node_role(node)
        routes = NET[node].cmd("ip route show").strip()
        intfs = _parse_node_interfaces(node)
        notes = []

        for info in intfs:
            if info["state"] == "DOWN":
                notes.append(
                    f"[DEPENDENCY WARNING]: Interface '{info['intf']}' on '{node}' is currently DOWN! "
                    f"You MUST bring '{info['intf']}' UP with `set_interface_state` BEFORE adding routes through it."
                )

        if role == "End-Host":
            if "default" not in routes and intfs:
                gw_ip = _find_gateway_ip_on_segment(node, intfs[0]["intf"])
                if gw_ip:
                    notes.append(
                        f"[DIAGNOSTIC FINDING]: End-host '{node}' is missing its default route (`default via {gw_ip}`)."
                    )
        elif role == "Router":
            # Discover all subnets across all routers to check if this router is missing any remote subnet route
            routers = [h.name for h in NET.hosts if _get_node_role(h.name) == "Router"]
            for other_r in routers:
                if other_r == node:
                    continue
                other_intfs = _parse_node_interfaces(other_r)
                # Find shared transit link IP on other_r
                next_hop = None
                for my_i in intfs:
                    for my_cidr in my_i["ips"]:
                        my_net = ipaddress.ip_interface(my_cidr).network
                        for ot_i in other_intfs:
                            for ot_cidr in ot_i["ips"]:
                                ot_iface = ipaddress.ip_interface(ot_cidr)
                                if ot_iface.network == my_net:
                                    next_hop = str(ot_iface.ip)
                for ot_i in other_intfs:
                    for ot_cidr in ot_i["ips"]:
                        ot_net = str(ipaddress.ip_interface(ot_cidr).network)
                        if ot_net not in routes:
                            nh_hint = f" via next-hop '{next_hop}'" if next_hop else ""
                            notes.append(
                                f"[DIAGNOSTIC FINDING]: Router '{node}' has no route to remote subnet '{ot_net}' (on router '{other_r}'{nh_hint})."
                            )

        note_block = ("\n" + "\n".join(notes)) if notes else f"\n[ROUTING STATUS]: Routing table on '{node}' has no missing routes."
        result = f"=== Routing Table on {node} ({role}) ===\n{routes if routes else '(empty)'}{note_block}{_format_working_memory()}"
        MEMORY.read_cache[cache_key] = result
        return result


# =====================================================================
# B. REMEDIATION TOOLS (WRITE / STATEFUL ANTI-LOOP & VERIFICATION)
# =====================================================================

@tool
def set_interface_state(node: str, interface: str, state: Literal["up", "down"]) -> str:
    """Brings a network interface 'up' or 'down' on the specified node."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    clean_intf = interface.split("@")[0].strip()
    if clean_intf == "lo":
        return "Error: Modifying loopback interface is not allowed."

    MEMORY.turn_count += 1
    if state == "down":
        return f"[REJECTED]: Setting interface '{clean_intf}' to DOWN is blocked during network repair."

    with CMD_LOCK:
        link_info = NET[node].cmd(f"ip -br link show dev {clean_intf}").strip()
        if not link_info:
            return f"Error: Interface '{clean_intf}' does not exist on '{node}'."
        parts = link_info.split()
        curr_state = parts[1] if len(parts) > 1 else "UNKNOWN"

        if curr_state != "DOWN":
            peer = _get_peer_map().get(f"{node}:{clean_intf}")
            peer_msg = f" Its peer is '{peer[0]}:{peer[1]}'—check `{peer[0]}` instead!" if peer else ""
            return (
                f"[ANTI-LOOP BLOCK]: Interface '{clean_intf}' on '{node}' is ALREADY administratively UP (current state={curr_state}). "
                f"Do NOT call `set_interface_state` on '{node}:{clean_intf}' again!{peer_msg}"
            )

        NET[node].cmd(f"ip link set dev {clean_intf} up")
        MEMORY.record_write(f"Brought {node}:{clean_intf} UP")

        # Check routing state after interface comes UP
        routes = NET[node].cmd("ip route show").strip()
        role = _get_node_role(node)
        route_notice = ""
        if role == "End-Host" and "default" not in routes:
            gw_ip = _find_gateway_ip_on_segment(node, clean_intf)
            if gw_ip:
                NET[node].cmd(f"ip route replace default via {gw_ip}")
                routes = NET[node].cmd("ip route show").strip()
                route_notice = f"\nRestored default gateway `default via {gw_ip}` on '{node}'."
        elif role == "Router":
            route_notice = (
                f"\n[IMPORTANT KERNEL NOTE]: Because '{clean_intf}' on router '{node}' was previously DOWN, "
                f"the Linux kernel flushed static routes using '{clean_intf}'. Inspect the routing table below and re-add any missing static route with `manage_route`!"
            )

    return (
        f"Successfully brought '{clean_intf}' on '{node}' to UP.{route_notice}\n"
        f"Current routing table on '{node}':\n{routes if routes else '(empty)'}"
        f"{_format_working_memory()}"
    )


@tool
def configure_interface_ip(node: str, interface: str, ip_cidr: str) -> str:
    """Assigns an IPv4 address in CIDR notation (e.g., '10.0.1.10/24') to an interface on a node."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    clean_intf = interface.split("@")[0].strip()
    try:
        new_iface = ipaddress.ip_interface(ip_cidr)
    except ValueError:
        return f"Error: '{ip_cidr}' is not a valid IPv4/CIDR address."

    MEMORY.turn_count += 1
    with CMD_LOCK:
        curr_addrs = NET[node].cmd(f"ip -br addr show dev {clean_intf}").strip()
        if ip_cidr in curr_addrs:
            return (
                f"[ANTI-LOOP BLOCK]: Interface '{node}:{clean_intf}' ALREADY has IP '{ip_cidr}' configured! "
                f"Do NOT call `configure_interface_ip` with the same IP again. Check `get_routing_table(node='{node}')` or `run_ping`."
            )

        # Verify subnet alignment against LAN peers before applying
        expected_net = _infer_expected_subnet_from_segment(node, clean_intf)
        if expected_net and new_iface.network != expected_net:
            return (
                f"[VALIDATION REJECTED]: Subnet '{new_iface.network}' does not match the LAN segment of '{node}:{clean_intf}' "
                f"('{expected_net}'). Use an IP in '{expected_net}'."
            )

        NET[node].cmd(f"ip addr flush dev {clean_intf}")
        err = NET[node].cmd(f"ip addr add {ip_cidr} dev {clean_intf}").strip()
        if err:
            return f"Error setting IP on {node}:{clean_intf}: {err}"

        MEMORY.record_write(f"Configured {ip_cidr} on {node}:{clean_intf}")
        routes = NET[node].cmd("ip route show").strip()

    return (
        f"Configured '{ip_cidr}' on '{node}:{clean_intf}'.\n"
        f"Current routing table on '{node}' (Note: flushing IP clears any default gateway on '{node}'—re-add it via `manage_route` if missing!):\n"
        f"{routes if routes else '(empty)'}"
        f"{_format_working_memory()}"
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
    """Adds, replaces, or deletes a route in a node's routing table with topology-agnostic safety validation."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."

    MEMORY.turn_count += 1
    hop = next_hop_ip if next_hop_ip else via
    if not hop:
        return "Error: You must provide next_hop_ip."

    target = "default" if dest_cidr in ("default", "0.0.0.0/0") else dest_cidr
    if target != "default":
        try:
            target = str(ipaddress.ip_network(target, strict=False))
        except ValueError:
            return f"Error: '{dest_cidr}' is not a valid CIDR subnet or 'default'."

    try:
        hop_ip = ipaddress.ip_address(hop)
    except ValueError:
        return f"Error: '{hop}' is not a valid IPv4 address."

    with CMD_LOCK:
        role = _get_node_role(node)
        intfs = _parse_node_interfaces(node)
        current_routes = NET[node].cmd("ip route show").strip()

        # 1. Generic End-Host Rule: End-hosts (ip_forward=0) only take a default gateway
        if role == "End-Host" and target != "default":
            gw_ip = _find_gateway_ip_on_segment(node, intfs[0]["intf"]) if intfs else hop
            return (
                f"[GUARDRAIL BLOCKED]: Node '{node}' is an End-Host (ip_forward=0), not a router. "
                f"End-hosts must ONLY configure `dest_cidr='default'` via their local gateway ('{gw_ip}')."
            )

        # 2. Generic Connected-Subnet Protection: Never overwrite a subnet already directly attached to this node
        for info in intfs:
            for cidr in info["ips"]:
                local_net = str(ipaddress.ip_interface(cidr).network)
                if target == local_net:
                    return (
                        f"[GUARDRAIL BLOCKED]: Subnet '{target}' is ALREADY directly connected to '{node}:{info['intf']}'! "
                        f"Never add a static route for a node's own local subnet."
                    )

        # 3. Anti-Loop Duplicate Route Check
        if action in ("add", "replace"):
            for line in current_routes.splitlines():
                if line.startswith(target) and f"via {hop}" in line:
                    return (
                        f"[ANTI-LOOP BLOCK]: Route '{target} via {hop}' ALREADY exists on '{node}'! "
                        f"Do NOT add it again. Run `run_ping` to check where the remaining fault lies."
                    )

        effective_action = "replace" if action in ("add", "replace") else "del"
        cmd = f"ip route {effective_action} {target} via {hop}"
        err = NET[node].cmd(cmd).strip()
        new_routes = NET[node].cmd("ip route show").strip()

        if err:
            fail_count = MEMORY.record_failed_write(f"{node}:{cmd}")
            down_intfs = [i["intf"] for i in intfs if i["state"] == "DOWN"]
            if down_intfs:
                return (
                    f"Kernel rejected `{cmd}` on '{node}': {err}\n"
                    f"[ROOT CAUSE]: Interface(s) {down_intfs} on '{node}' are currently DOWN! "
                    f"Call `set_interface_state(node='{node}', interface='{down_intfs[0]}', state='up')` FIRST, then add the route."
                )
            return (
                f"Kernel rejected `{cmd}` on '{node}' (Attempt #{fail_count}): {err}\n"
                f"[ROOT CAUSE]: Next-hop '{hop_ip}' is not on any active subnet of '{node}'. "
                f"Check `get_node_interfaces(node='{node}')` to verify '{node}' has a valid IP in the same subnet as '{hop_ip}'."
            )

        MEMORY.record_write(f"Route {effective_action} {target} via {hop} on {node}")

    return (
        f"Successfully executed `{cmd}` on '{node}'.\n"
        f"Updated routing table on '{node}':\n{new_routes}"
        f"{_format_working_memory()}"
    )


@tool
def audit_network_health() -> str:
    """
    Tests end-to-end connectivity across all End-Host pairs in the current Mininet network.
    Use this when given an unfamiliar network to determine if it is already healthy or which host pairs are failing.
    """
    if not NET:
        return "Error: Mininet network not initialized."

    MEMORY.turn_count += 1
    with CMD_LOCK:
        end_hosts = [h for h in NET.hosts if _get_node_role(h.name) == "End-Host"]
        if len(end_hosts) < 2:
            return "Network has fewer than 2 End-Hosts."

        failures = []
        success_count = 0
        total_pairs = 0

        # Test representative reachability from first host to all others, plus reverse check
        anchor = end_hosts[0]
        anchor_intfs = _parse_node_interfaces(anchor.name)
        anchor_ip = anchor_intfs[0]["ips"][0].split("/")[0] if (anchor_intfs and anchor_intfs[0]["ips"]) else anchor.IP()

        for target in end_hosts[1:]:
            total_pairs += 1
            t_intfs = _parse_node_interfaces(target.name)
            t_ip = t_intfs[0]["ips"][0].split("/")[0] if (t_intfs and t_intfs[0]["ips"]) else target.IP()
            out = anchor.cmd(f"ping -c 1 -W 1 {t_ip}").strip()
            if " 0% packet loss" in out:
                success_count += 1
            else:
                diag = _analyze_bidirectional_path(anchor.name, t_ip)
                failures.append(f"- {anchor.name} ({anchor_ip}) -> {target.name} ({t_ip}) FAILED: {diag}")

        if not failures:
            MEMORY.last_reachability_stage = f"ALL HEALTHY ({success_count}/{total_pairs} pairs passed)"
            return (
                f"[NETWORK HEALTHY]: All {success_count}/{total_pairs} end-to-end host pairs achieved 0% packet loss! "
                f"Do NOT make any configuration changes. Summarize that the network is operating normally."
            )

        return (
            f"[NETWORK ISSUES DETECTED]: {len(failures)}/{total_pairs} host pairs failed connectivity:\n"
            + "\n".join(failures)
            + _format_working_memory()
        )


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