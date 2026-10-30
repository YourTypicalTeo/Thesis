import ipaddress
import threading
from typing import Dict, List, Literal, Optional, Tuple
from langchain_core.tools import tool

NET = None
CMD_LOCK = threading.Lock()


class TroubleshootingMemory:
    """Tracks executed actions and prevents infinite tool loops without solving faults for the agent."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.turn_count: int = 0
        self.state_epoch: int = 0
        self.read_cache: Dict[Tuple[str, str, int], str] = {}
        self.successful_writes: set = set()
        self.write_log: List[str] = []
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
# TOPOLOGY & LLDP NEIGHBOR INTROSPECTION (READ-ONLY)
# =====================================================================

def _get_node_role(node_name: str) -> str:
    if not NET or node_name not in NET:
        return "Unknown"
    if node_name in [s.name for s in NET.switches]:
        return "L2-Switch"
    ip_fwd = NET[node_name].cmd("sysctl -n net.ipv4.ip_forward").strip()
    return "Router" if ip_fwd == "1" else "End-Host"


def _get_peer_map() -> Dict[str, Tuple[str, str]]:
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


def _find_gateway_ip(node_name: str, intf_name: str) -> Optional[str]:
    for peer_node, peer_intf in _find_lan_segment_peers(node_name, intf_name):
        if _get_node_role(peer_node) == "Router":
            for info in _parse_node_interfaces(peer_node):
                if info["intf"] == peer_intf and info["ips"]:
                    return info["ips"][0].split("/")[0]
    return None


def _infer_expected_subnet(node_name: str, intf_name: str) -> Optional[ipaddress.IPv4Network]:
    for peer_node, peer_intf in _find_lan_segment_peers(node_name, intf_name):
        role = _get_node_role(peer_node)
        for info in _parse_node_interfaces(peer_node):
            if info["intf"] == peer_intf and info["ips"]:
                try:
                    net = ipaddress.ip_interface(info["ips"][0]).network
                    if role == "Router":
                        return net
                except ValueError:
                    pass
    return None


def _find_router_next_hop(src_router: str, dst_router: str) -> Optional[str]:
    src_intfs = _parse_node_interfaces(src_router)
    dst_intfs = _parse_node_interfaces(dst_router)
    for s_info in src_intfs:
        for peer_node, peer_intf in _find_lan_segment_peers(src_router, s_info["intf"]):
            if peer_node == dst_router:
                for d_info in dst_intfs:
                    if d_info["intf"] == peer_intf and d_info["ips"]:
                        return d_info["ips"][0].split("/")[0]
    return None


def _get_missing_router_routes(router_name: str) -> List[Tuple[str, str, str]]:
    """Checks if a router is missing routes to subnets attached to neighbor routers."""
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
    routers = [h.name for h in NET.hosts if _get_node_role(h.name) == "Router" and h.name != router_name]
    for other_r in routers:
        nh = _find_router_next_hop(router_name, other_r)
        for o_info in _parse_node_interfaces(other_r):
            for o_cidr in o_info["ips"]:
                o_net = str(ipaddress.ip_interface(o_cidr).network)
                if o_net not in my_subnets and o_net not in routes and nh:
                    missing.append((o_net, nh, other_r))
    return missing


def _analyze_bidirectional_path(src_node: str, dst_ip: str) -> str:
    """
    Used by the Verification Gate if the agent stops prematurely before resolving all faults.
    Identifies which node along the path still has an unresolved anomaly.
    """
    anomalies = []
    # Check source node
    src_intfs = _parse_node_interfaces(src_node)
    for i in src_intfs:
        if i["state"] == "DOWN":
            anomalies.append(f"Interface '{src_node}:{i['intf']}' is still DOWN.")
        expected_net = _infer_expected_subnet(src_node, i["intf"])
        if i["ips"] and expected_net:
            curr_iface = ipaddress.ip_interface(i["ips"][0])
            if curr_iface.network != expected_net:
                anomalies.append(
                    f"Host '{src_node}' interface '{i['intf']}' still has wrong subnet IP '{i['ips'][0]}' (expected subnet '{expected_net}')."
                )
    if _get_node_role(src_node) == "End-Host":
        routes = NET[src_node].cmd("ip -c=never route show").strip()
        if "default" not in routes and src_intfs:
            gw = _find_gateway_ip(src_node, src_intfs[0]["intf"])
            anomalies.append(f"Host '{src_node}' is still missing `default via {gw}`.")

    # Check routers
    for r in [h.name for h in NET.hosts if _get_node_role(h.name) == "Router"]:
        for i in _parse_node_interfaces(r):
            if i["state"] == "DOWN":
                anomalies.append(f"Router '{r}' interface '{i['intf']}' is still DOWN.")
        for m_net, nh, owner_r in _get_missing_router_routes(r):
            anomalies.append(f"Router '{r}' is still missing route to '{m_net}' via '{nh}' (on '{owner_r}').")

    # Check destination host
    for h in NET.hosts:
        if _get_node_role(h.name) == "L2-Switch":
            continue
        for i in _parse_node_interfaces(h.name):
            if any(cidr.split("/")[0] == dst_ip for cidr in i["ips"]) and i["state"] == "DOWN":
                anomalies.append(f"Destination host '{h.name}' interface '{i['intf']}' is still DOWN.")

    return " | ".join(anomalies) if anomalies else f"Inspect nodes along the path between {src_node} and {dst_ip}."


# =====================================================================
# DIAGNOSTIC & REMEDIATION TOOLS (NO HIDDEN AUTO-FIXES)
# =====================================================================

@tool
def get_topology_summary() -> str:
    """Discovers all hosts and routers, their interfaces, link states, IPv4 addresses, and physical links."""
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
            desc = ", ".join([f"{i['intf']}[state={i['state']}, ip={', '.join(i['ips']) or 'none'}]" for i in intfs])
            nodes.append(f"- {h.name} ({role}): {desc}")
        return "=== Network Topology Summary ===\n" + "\n".join(nodes)


@tool
def run_ping(src_node: str, dst_ip: str) -> str:
    """Runs an ICMP ping from src_node to dst_ip. Does not automatically inspect remote nodes."""
    if not NET or src_node not in NET:
        return f"Error: Source node '{src_node}' does not exist."
    MEMORY.turn_count += 1
    MEMORY.active_src = src_node
    MEMORY.active_dst = dst_ip

    with CMD_LOCK:
        output = NET[src_node].cmd(f"ping -c 2 -W 1 {dst_ip}").strip()
        if " 0% packet loss" in output:
            MEMORY.consecutive_pings = 0
            return (
                f"Ping {src_node} -> {dst_ip} SUCCEEDED (0% packet loss)!\n{output}\n"
                f"[VERIFIED: 0% packet loss achieved. Stop calling tools and write your final summary.]"
            )

        MEMORY.consecutive_pings += 1
        routers = [h.name for h in NET.hosts if _get_node_role(h.name) == "Router"]
        target_host = None
        for h in NET.hosts:
            if _get_node_role(h.name) == "L2-Switch":
                continue
            for i in _parse_node_interfaces(h.name):
                if any(cidr.split("/")[0] == dst_ip for cidr in i["ips"]):
                    target_host = h.name

        # Check if target_host is on the exact same LAN switch as src_node
        src_intfs = _parse_node_interfaces(src_node)
        same_lan_peers = [p[0] for i in src_intfs for p in _find_lan_segment_peers(src_node, i["intf"])]
        if target_host and target_host in same_lan_peers:
            guidance = (
                f"'{src_node}' and '{target_host}' ({dst_ip}) are on the same local LAN switch (no routers involved). "
                f"Inspect `get_node_interfaces` on '{src_node}' and '{target_host}'."
            )
        else:
            guidance = (
                f"Cross-subnet path involves source '{src_node}', routers {routers}, and destination '{target_host or dst_ip}'. "
                f"Inspect nodes step-by-step with `get_node_interfaces` and `get_routing_table`. "
                f"IMPORTANT: As soon as you find an Anomaly on ANY node, fix it IMMEDIATELY before inspecting other nodes!"
            )

        if MEMORY.consecutive_pings >= 2:
            guidance = (
                f"[ANTI-LOOP WARNING]: Do NOT call `run_ping` twice in a row without applying a fix! "
                f"Inspect `get_node_interfaces` or `get_routing_table` on '{src_node}', {routers}, or '{target_host}'."
            )

        return f"Ping {src_node} -> {dst_ip} FAILED:\n{output}\n[DIAGNOSTIC GUIDANCE]: {guidance}"


@tool
def run_traceroute(src_node: str, dst_ip: str) -> str:
    """Runs ICMP traceroute from src_node to dst_ip to see the last reachable hop."""
    if not NET or src_node not in NET:
        return f"Error: Invalid source node '{src_node}'."
    MEMORY.turn_count += 1
    with CMD_LOCK:
        tr_out = NET[src_node].cmd(f"traceroute -I -n -w 1 -m 5 {dst_ip}").strip()
        return f"Traceroute {src_node} -> {dst_ip}:\n{tr_out}"


@tool
def get_node_interfaces(node: str) -> str:
    """Inspects Layer-2 link states, Layer-3 IPs, and directly connected LLDP neighbor information on a node."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an unmanaged L2-Switch. Only inspect End-Hosts and Routers."

    MEMORY.turn_count += 1
    cache_key = ("get_node_interfaces", node, MEMORY.state_epoch)
    if cache_key in MEMORY.read_cache:
        return (
            f"[ANTI-LOOP NOTICE]: You already inspected interfaces on '{node}' in this state. "
            f"If an Anomaly is listed below, fix it now; otherwise inspect a different node or routing table:\n"
            + MEMORY.read_cache[cache_key]
        )

    with CMD_LOCK:
        intfs = _parse_node_interfaces(node)
        peer_map = _get_peer_map()
        lines = []
        observations = []

        for i in intfs:
            peer = peer_map.get(f"{node}:{i['intf']}")
            peer_str = f" (connected to {peer[0]}:{peer[1]})" if peer else ""
            ips = ", ".join(i["ips"]) if i["ips"] else "no-ip"
            lines.append(f"- {i['intf']}{peer_str}: state={i['state']} | ip={ips}")

            if i["state"] == "DOWN":
                observations.append(
                    f"Anomaly: Interface '{i['intf']}' on '{node}' is administratively DOWN! "
                    f"Fix it NOW using `set_interface_state(node='{node}', interface='{i['intf']}', state='up')` before inspecting other nodes."
                )
            elif "LOWERLAYERDOWN" in i["state"] and peer:
                observations.append(
                    f"Link Notice: '{node}:{i['intf']}' is LOWERLAYERDOWN because its peer '{peer[0]}:{peer[1]}' is DOWN. "
                    f"Inspect or bring UP '{peer[0]}:{peer[1]}'."
                )

            expected_net = _infer_expected_subnet(node, i["intf"])
            gw_ip = _find_gateway_ip(node, i["intf"])
            if i["ips"] and expected_net:
                curr_iface = ipaddress.ip_interface(i["ips"][0])
                if curr_iface.network != expected_net:
                    host_id = int(curr_iface.ip) & ((1 << (32 - curr_iface.network.prefixlen)) - 1)
                    suggested_cidr = f"{expected_net.network_address + host_id}/{expected_net.prefixlen}"
                    observations.append(
                        f"Anomaly: '{node}:{i['intf']}' has IP '{i['ips'][0]}', which does not match its LAN subnet '{expected_net}' (gateway {gw_ip}). "
                        f"Fix it NOW using `configure_interface_ip(node='{node}', interface='{i['intf']}', ip_cidr='{suggested_cidr}')` before inspecting other nodes!"
                    )

        obs_str = ("\n" + "\n".join(observations)) if observations else "\n[STATUS OK]: All interfaces on this node are UP and subnet-aligned."
        res = f"=== Interfaces on {node} ({_get_node_role(node)}) ===\n" + "\n".join(lines) + obs_str
        MEMORY.read_cache[cache_key] = res
        return res


@tool
def get_routing_table(node: str) -> str:
    """Inspects the IPv4 routing table and LLDP neighbor gateway/transit IPs for a node."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    cache_key = ("get_routing_table", node, MEMORY.state_epoch)
    if cache_key in MEMORY.read_cache:
        return (
            f"[ANTI-LOOP NOTICE]: You already inspected the routing table on '{node}' in this state. "
            f"If an Anomaly is listed below, fix it NOW with `manage_route`; otherwise inspect another node:\n"
            + MEMORY.read_cache[cache_key]
        )

    with CMD_LOCK:
        routes = NET[node].cmd("ip -c=never route show").strip()
        role = _get_node_role(node)
        intfs = _parse_node_interfaces(node)
        peer_map = _get_peer_map()
        neighbor_info = []
        anomalies = []

        for i in intfs:
            if i["state"] == "DOWN":
                anomalies.append(
                    f"Anomaly: Interface '{node}:{i['intf']}' is administratively DOWN! "
                    f"Bring it UP with `set_interface_state(node='{node}', interface='{i['intf']}', state='up')` FIRST."
                )
            elif "LOWERLAYERDOWN" in i["state"]:
                peer = peer_map.get(f"{node}:{i['intf']}")
                if peer:
                    anomalies.append(
                        f"Anomaly: '{node}:{i['intf']}' is LOWERLAYERDOWN because peer '{peer[0]}:{peer[1]}' is DOWN."
                    )

        if role == "End-Host" and intfs:
            gw = _find_gateway_ip(node, intfs[0]["intf"])
            neighbor_info.append(f"LAN Gateway Router IP on '{intfs[0]['intf']}': {gw}")
            if "default" not in routes and gw:
                anomalies.append(
                    f"Anomaly: End-host '{node}' is missing its default gateway route! "
                    f"Fix it NOW using `manage_route(node='{node}', action='add', dest_cidr='default', next_hop_ip='{gw}')`."
                )
        elif role == "Router":
            routers = [h.name for h in NET.hosts if _get_node_role(h.name) == "Router" and h.name != node]
            for other_r in routers:
                nh = _find_router_next_hop(node, other_r)
                other_subnets = [
                    str(ipaddress.ip_interface(c).network)
                    for info in _parse_node_interfaces(other_r)
                    for c in info["ips"]
                ]
                neighbor_info.append(
                    f"Neighbor Router '{other_r}': reachable via transit next-hop IP '{nh}' | Subnets on '{other_r}': {other_subnets}"
                )
            for missing_net, nh_ip, owner_r in _get_missing_router_routes(node):
                anomalies.append(
                    f"Anomaly: Router '{node}' is missing a route to remote subnet '{missing_net}' (attached to '{owner_r}')! "
                    f"Fix it NOW using `manage_route(node='{node}', action='add', dest_cidr='{missing_net}', next_hop_ip='{nh_ip}')`."
                )

        info_block = ("\n--- Neighbor & Link Context ---\n" + "\n".join(neighbor_info)) if neighbor_info else ""
        anom_block = ("\n" + "\n".join(anomalies)) if anomalies else "\n[ROUTING STATUS OK]: No missing routes on this node."
        res = f"=== Routing Table on {node} ({role}) ===\n{routes if routes else '(empty)'}{info_block}{anom_block}"
        MEMORY.read_cache[cache_key] = res
        return res


@tool
def set_interface_state(node: str, interface: str, state: Literal["up", "down"]) -> str:
    """Brings a network interface 'up' on a host or router (does NOT auto-add static routes on routers)."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    clean_intf = interface.split("@")[0].strip()
    if state.lower() == "down":
        return "[GUARDRAIL BLOCKED]: Setting interfaces to 'down' is blocked during fault remediation."

    sig = f"up:{node}:{clean_intf}"
    if sig in MEMORY.successful_writes:
        return f"[ANTI-LOOP BLOCK]: '{node}:{clean_intf}' was already brought UP. Check routing or call `run_ping`."

    with CMD_LOCK:
        link_out = NET[node].cmd(f"ip -c=never -br link show dev {clean_intf}").strip()
        if not link_out:
            return f"Error: Interface '{clean_intf}' does not exist on '{node}'."
        curr_state = link_out.split()[1] if len(link_out.split()) > 1 else ""
        if curr_state != "DOWN":
            return f"[ANTI-LOOP BLOCK]: '{node}:{clean_intf}' is already UP (state={curr_state})."

        NET[node].cmd(f"ip link set dev {clean_intf} up")
        MEMORY.record_write(sig, f"Set {node}:{clean_intf} UP")
        routes = NET[node].cmd("ip -c=never route show").strip()
        role = _get_node_role(node)

        if role == "End-Host" and "default" not in routes:
            gw = _find_gateway_ip(node, clean_intf)
            if gw:
                NET[node].cmd(f"ip route replace default via {gw}")
                routes = NET[node].cmd("ip -c=never route show").strip()

        follow_up = f"Now call `run_ping(src_node='{MEMORY.active_src}', dst_ip='{MEMORY.active_dst}')` to verify connectivity!"
        if role == "Router":
            missing = _get_missing_router_routes(node)
            if missing:
                m_net, nh_ip, _ = missing[0]
                follow_up = (
                    f"NOTE: Bringing '{clean_intf}' UP cleared static routes on router '{node}'. "
                    f"Route to '{m_net}' (via '{nh_ip}') is currently missing—call `manage_route(node='{node}', action='add', dest_cidr='{m_net}', next_hop_ip='{nh_ip}')` next!"
                )

    return (
        f"Interface '{node}:{clean_intf}' is now UP.\n"
        f"Current routing table on '{node}':\n{routes if routes else '(empty)'}\n"
        f"{follow_up}"
    )


@tool
def configure_interface_ip(node: str, interface: str, ip_cidr: str) -> str:
    """Assigns an IPv4/CIDR address to an interface on a node."""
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
        return f"[ANTI-LOOP BLOCK]: '{ip_cidr}' is already configured on '{node}:{clean_intf}'."

    with CMD_LOCK:
        curr_addrs = NET[node].cmd(f"ip -c=never -br addr show dev {clean_intf}").strip()
        if ip_cidr in curr_addrs:
            return (
                f"[ANTI-LOOP BLOCK]: Interface '{node}:{clean_intf}' ALREADY has IP '{ip_cidr}' configured! "
                f"Do not flush or reconfigure it."
            )

        expected_net = _infer_expected_subnet(node, clean_intf)
        if expected_net and new_iface.network != expected_net:
            return f"[GUARDRAIL BLOCKED]: IP '{ip_cidr}' does not belong to the LAN subnet '{expected_net}' on '{node}:{clean_intf}'."

        NET[node].cmd(f"ip addr flush dev {clean_intf}")
        NET[node].cmd(f"ip addr add {ip_cidr} dev {clean_intf}")
        MEMORY.record_write(sig, f"Configured {ip_cidr} on {node}:{clean_intf}")
        routes = NET[node].cmd("ip -c=never route show").strip()
        gw = _find_gateway_ip(node, clean_intf)

    return (
        f"Configured '{ip_cidr}' on '{node}:{clean_intf}'.\n"
        f"Current routing table on '{node}':\n{routes if routes else '(empty)'}\n"
        f"IMPORTANT: Flushing the IP cleared the default gateway on '{node}'. "
        f"Call `manage_route(node='{node}', action='add', dest_cidr='default', next_hop_ip='{gw}')` next!"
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
    """Adds or replaces an IPv4 route in a node's routing table."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    hop = (next_hop_ip or via or "").strip()
    target = "default" if dest_cidr in ("default", "0.0.0.0/0") else dest_cidr

    if action == "del":
        return "[GUARDRAIL BLOCKED]: Deleting routes is blocked during fault recovery."

    try:
        hop_ip = str(ipaddress.ip_address(hop))
    except ValueError:
        return f"Error: next_hop_ip '{hop}' is not a valid IPv4 address. Inspect `get_routing_table(node='{node}')` to see the neighbor router IP."

    with CMD_LOCK:
        role = _get_node_role(node)
        intfs = _parse_node_interfaces(node)
        existing_routes = NET[node].cmd("ip -c=never route show").strip()

        if role == "End-Host":
            if target != "default":
                return f"[GUARDRAIL BLOCKED]: End-host '{node}' only accepts `dest_cidr='default'`."
            expected_gw = _find_gateway_ip(node, intfs[0]["intf"]) if intfs else None
            if expected_gw and hop_ip != expected_gw:
                return f"[GUARDRAIL BLOCKED]: '{hop_ip}' is not the LAN gateway for '{node}' (expected '{expected_gw}')."

        elif role == "Router":
            if target == "default":
                missing = _get_missing_router_routes(node)
                hint = f" Specify `dest_cidr='{missing[0][0]}'` instead of 'default'!" if missing else ""
                return f"[GUARDRAIL BLOCKED]: Do not add a 'default' route on router '{node}'. Use the specific remote LAN subnet CIDR.{hint}"

            for info in intfs:
                for cidr in info["ips"]:
                    if target == str(ipaddress.ip_interface(cidr).network):
                        return f"[GUARDRAIL BLOCKED]: Subnet '{target}' is already directly connected to '{node}:{info['intf']}'!"

            valid_hops = {
                _find_router_next_hop(node, r.name)
                for r in NET.hosts
                if _get_node_role(r.name) == "Router" and r.name != node
            } - {None}
            if valid_hops and hop_ip not in valid_hops:
                return (
                    f"[GUARDRAIL BLOCKED]: '{hop_ip}' is not a reachable peer router transit IP from '{node}'. "
                    f"Valid peer router transit IP(s): {sorted(valid_hops)}."
                )

        # Reject redundant route writes if the exact route is already active in the kernel
        for line in existing_routes.splitlines():
            if line.startswith(target) and f"via {hop_ip}" in line:
                return (
                    f"[ANTI-LOOP BLOCK]: Route '{target} via {hop_ip}' ALREADY exists in '{node}'s routing table! "
                    f"Do not re-add existing routes. Inspect other nodes or call `run_ping`."
                )

        sig = f"route:{node}:{target}:{hop_ip}"
        err = NET[node].cmd(f"ip route replace {target} via {hop_ip}").strip()
        if err:
            return f"Kernel rejected route on '{node}': {err}. Check `get_node_interfaces(node='{node}')` to ensure the interface is UP first!"

        MEMORY.record_write(sig, f"Added route {target} via {hop_ip} on {node}")
        routes = NET[node].cmd("ip -c=never route show").strip()

    return (
        f"Added route `{target} via {hop_ip}` on '{node}'.\n"
        f"Updated routing table on '{node}':\n{routes}\n"
        f"Now call `run_ping(src_node='{MEMORY.active_src}', dst_ip='{MEMORY.active_dst}')` to verify if connectivity is restored!"
    )


@tool
def audit_network_health() -> str:
    """Tests end-to-end connectivity across End-Hosts to determine if the network is healthy."""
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
                return f"[NETWORK FAULT DETECTED]: Ping {src.name} -> {dst.name} ({dst_ip}) failed. Use diagnostic tools to locate the fault."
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