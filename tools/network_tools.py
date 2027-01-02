import collections
import ipaddress
import re
import threading
from typing import Any, Dict, List, Literal, Optional, Tuple
from langchain_core.tools import tool

NET: Any = None
CMD_LOCK = threading.Lock()
MAX_PACKET_LOSS_PCT = 10.0

class TroubleshootingMemory:
    """Tracks executed actions, prevents infinite tool loops, and stores pre-change rollback snapshots."""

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
        self.is_global_audit: bool = False
        self.consecutive_pings: int = 0
        self.last_snapshot: Optional[Dict[str, Any]] = None

    def record_write(self, sig: str, description: str):
        if self.last_snapshot is None and NET is not None:
            self.last_snapshot = _capture_raw_snapshot()
        self.state_epoch += 1
        self.successful_writes.add(sig)
        self.write_log.append(description)
        self.consecutive_pings = 0


MEMORY = TroubleshootingMemory()


def reset_agent_memory():
    """Resets agent working memory before a new scenario or topology."""
    MEMORY.reset()


# =====================================================================
# CONFIGURATION SNAPSHOT & ROLLBACK ENGINE
# =====================================================================

def _capture_raw_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {}
    if not NET:
        return snap
    for h in NET.hosts:
        if _get_node_role(h.name) == "L2-Switch":
            continue
        intfs = _parse_node_interfaces(h.name)
        routes = [
            line.strip()
            for line in h.cmd("ip -c=never route show").splitlines()
            if line.strip() and "proto kernel" not in line
        ]
        ipt = h.cmd("iptables-save").strip()
        snap[h.name] = {"intfs": intfs, "routes": routes, "iptables": ipt}
    return snap


def restore_last_snapshot() -> Tuple[bool, str]:
    if not NET or not MEMORY.last_snapshot:
        return False, "No configuration snapshot available to rollback."
    with CMD_LOCK:
        for node_name, data in MEMORY.last_snapshot.items():
            if node_name not in NET:
                continue
            node = NET[node_name]
            for info in data["intfs"]:
                intf = info["intf"]
                node.cmd(f"tc qdisc del dev {intf} root 2>/dev/null")
                node.cmd(f"ip addr flush dev {intf}")
                for cidr in info["ips"]:
                    node.cmd(f"ip addr add {cidr} dev {intf}")
                st = "down" if info["state"] == "DOWN" else "up"
                node.cmd(f"ip link set dev {intf} {st}")
            node.cmd("ip route flush table main")
            for info in data["intfs"]:
                if info["state"] != "DOWN":
                    node.cmd(f"ip link set dev {info['intf']} down && ip link set dev {info['intf']} up")
            for r in data["routes"]:
                node.cmd(f"ip route replace {r}")
            node.cmd("iptables -F")
    MEMORY.reset()
    return True, "Successfully rolled back network state to pre-remediation snapshot."


# =====================================================================
# ARBITRARY TOPOLOGY & MULTI-HOP GRAPH INTROSPECTION (READ-ONLY)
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


def _parse_node_interfaces(node_name: str) -> List[Dict[str, Any]]:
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
        qdisc_out = NET[node_name].cmd(f"tc qdisc show dev {intf}").strip()
        has_netem = "netem" in qdisc_out
        intfs.append({
            "node": node_name,
            "intf": intf,
            "state": parts[1],
            "flags": parts[2] if len(parts) > 2 else "",
            "ips": addr_map.get(intf, []),
            "qdisc": qdisc_out if has_netem else "",
        })
    return intfs


def _has_firewall_drops(node_name: str) -> List[str]:
    out = NET[node_name].cmd("iptables -S").strip()
    drops = []
    for line in out.splitlines():
        if ("-j DROP" in line or "-j REJECT" in line) and not line.startswith("-P"):
            drops.append(line.strip())
    return drops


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


def _find_direct_neighbor_hop(router_a: str, router_b: str) -> Optional[str]:
    """Returns router_b's transit IP if router_a and router_b are directly connected (1 hop)."""
    src_intfs = _parse_node_interfaces(router_a)
    dst_intfs = _parse_node_interfaces(router_b)
    for s_info in src_intfs:
        for peer_node, peer_intf in _find_lan_segment_peers(router_a, s_info["intf"]):
            if peer_node == router_b:
                for d_info in dst_intfs:
                    if d_info["intf"] == peer_intf and d_info["ips"]:
                        return d_info["ips"][0].split("/")[0]
    return None


def _find_router_next_hop(src_router: str, dst_router: str) -> Optional[str]:
    """
    Uses Breadth-First Search (BFS) over the discovered router topology graph
    to find the next-hop IP from src_router toward dst_router across N-hop networks!
    """
    if src_router == dst_router:
        return None
    routers = [h.name for h in NET.hosts if _get_node_role(h.name) == "Router"]
    queue = collections.deque([[src_router]])
    visited = {src_router}

    while queue:
        path = queue.popleft()
        curr = path[-1]
        if curr == dst_router and len(path) >= 2:
            first_hop_router = path[1]
            return _find_direct_neighbor_hop(src_router, first_hop_router)

        for r in routers:
            if r not in visited and _find_direct_neighbor_hop(curr, r) is not None:
                visited.add(r)
                queue.append(path + [r])
    return None


def _get_missing_router_routes(router_name: str) -> List[Tuple[str, str, str]]:
    """Checks all LAN/transit subnets across all routers in an N-router topology."""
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


def _scan_global_anomalies() -> List[str]:
    """
    Returns pure factual state observations across the topology (NO tool command syntax).
    """
    if not NET:
        return []
    down_anomalies = []
    other_anomalies = []

    for h in NET.hosts:
        role = _get_node_role(h.name)
        if role == "L2-Switch":
            continue
        intfs = _parse_node_interfaces(h.name)
        routes = NET[h.name].cmd("ip -c=never route show").strip()

        for i in intfs:
            if i["state"] == "DOWN":
                down_anomalies.append(f"Node '{h.name}' ({role}) interface '{i['intf']}' is administratively DOWN.")
            if i.get("qdisc"):
                other_anomalies.append(f"Node '{h.name}' interface '{i['intf']}' has active tc netem impairment ({i['qdisc']}).")
            expected_net = _infer_expected_subnet(h.name, i["intf"])
            if i["ips"] and expected_net:
                curr_iface = ipaddress.ip_interface(i["ips"][0])
                if curr_iface.network != expected_net:
                    other_anomalies.append(
                        f"Node '{h.name}' interface '{i['intf']}' has IP '{i['ips'][0]}' which mismatches attached LAN subnet '{expected_net}'."
                    )

        if all(i["state"] != "DOWN" for i in intfs):
            if role == "End-Host" and "default" not in routes and intfs:
                gw = _find_gateway_ip(h.name, intfs[0]["intf"])
                if gw:
                    other_anomalies.append(f"End-Host '{h.name}' is missing its default gateway route (LAN router IP is {gw}).")
            elif role == "Router":
                for m_net, nh, owner_r in _get_missing_router_routes(h.name):
                    other_anomalies.append(
                        f"Router '{h.name}' has no route to remote subnet '{m_net}' (owned by '{owner_r}', reachable via next-hop '{nh}')."
                    )

        fw_drops = _has_firewall_drops(h.name)
        if fw_drops:
            other_anomalies.append(f"Node '{h.name}' has active iptables DROP rules: {fw_drops}.")

    return down_anomalies + other_anomalies


def _analyze_bidirectional_path(src_node: str, dst_ip: str) -> str:
    """Used by the Verification Gate to report unresolved factual anomalies without giving away tool calls."""
    issues = _scan_global_anomalies()
    return " | ".join(issues[:4]) if issues else f"Connectivity between {src_node} and {dst_ip} is still failing."


# =====================================================================
# DIAGNOSTIC & REMEDIATION TOOLS (PURE TELEMETRY — NO COMMAND SPOON-FEEDING)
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
    """Runs an ICMP ping from src_node to dst_ip and reports packet loss and RTT latency."""
    if not NET or src_node not in NET:
        return f"Error: Source node '{src_node}' does not exist."
    MEMORY.turn_count += 1
    MEMORY.active_src = src_node
    MEMORY.active_dst = dst_ip

    with CMD_LOCK:
        output = NET[src_node].cmd(f"ping -c 10 -i 0.1 -W 1 {dst_ip}").strip()
        loss_match = re.search(r"(\d+(?:\.\d+)?)% packet loss", output)
        loss_pct = float(loss_match.group(1)) if loss_match else 100.0

        rtt_match = re.search(r"rtt min/avg/max/mdev = [\d\.]+/([\d\.]+)/", output)
        avg_rtt = float(rtt_match.group(1)) if rtt_match else 0.0

        if loss_pct <= MAX_PACKET_LOSS_PCT and avg_rtt < 100.0:
            MEMORY.consecutive_pings = 0
            if MEMORY.is_global_audit:
                remaining = _scan_global_anomalies()
                if remaining:
                    return (
                            f"Ping {src_node} -> {dst_ip} SUCCEEDED, but global network audit is not complete.\n"
                            f"Unresolved state observations on other nodes ({len(remaining)} remaining):\n"
                            + "\n".join(f"- {a}" for a in remaining[:4])
                    )
            return (
                f"Ping {src_node} -> {dst_ip} SUCCEEDED ({loss_pct:.0f}% packet loss <= {MAX_PACKET_LOSS_PCT:.0f}% threshold, avg RTT={avg_rtt:.2f}ms)!\n{output}\n"
                f"[VERIFIED: Healthy connectivity achieved. Stop calling tools and write your final summary.]"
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

        if (MAX_PACKET_LOSS_PCT < loss_pct < 100) or avg_rtt >= 100.0:
            return (
                f"Ping {src_node} -> {dst_ip} DEGRADED (Packet Loss={loss_pct}%, Avg RTT={avg_rtt:.1f}ms):\n{output}\n"
                f"[OBSERVATION]: High latency or partial packet loss indicates a traffic control (tc qdisc) impairment along the path ({routers})."
            )

        src_intfs = _parse_node_interfaces(src_node)
        same_lan_peers = [p[0] for i in src_intfs for p in _find_lan_segment_peers(src_node, i["intf"])]
        if target_host and target_host in same_lan_peers:
            guidance = f"Nodes '{src_node}' and '{target_host}' ({dst_ip}) share a local L2 switch. Inspect their interfaces."
        else:
            inspected = {k[1] for k in MEMORY.read_cache.keys() if k[0] == "get_node_interfaces"}
            candidates = [n for n in ([src_node] + routers + ([target_host] if target_host else [])) if n]
            uninspected = [n for n in candidates if n not in inspected]
            uninspected_hint = f" Uninspected nodes along path: {uninspected}." if uninspected else ""
            guidance = (
                f"Path involves source '{src_node}', routers {routers}, and destination '{target_host or dst_ip}'.{uninspected_hint} "
                f"Inspect interfaces, routing tables, or firewall rules on these nodes, and remediate any anomaly as soon as you find it."
            )

        return f"Ping {src_node} -> {dst_ip} FAILED:\n{output}\n[PATH CONTEXT]: {guidance}"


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
    """Inspects Layer-2 link states, Layer-3 IPs, QoS impairments, and LLDP neighbors on a node."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an unmanaged L2-Switch. Only inspect End-Hosts and Routers."

    MEMORY.turn_count += 1
    cache_key = ("get_node_interfaces", node, MEMORY.state_epoch)
    if cache_key in MEMORY.read_cache:
        return (
            f"[ANTI-LOOP NOTICE]: You already inspected interfaces on '{node}' in this state:\n"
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
            qdisc_str = f" | QoS={i['qdisc']}" if i.get("qdisc") else ""
            lines.append(f"- {i['intf']}{peer_str}: state={i['state']} | ip={ips}{qdisc_str}")

            if i["state"] == "DOWN":
                observations.append(
                    f"Anomaly: Interface '{i['intf']}' on '{node}' is administratively DOWN."
                )
            elif "LOWERLAYERDOWN" in i["state"] and peer:
                observations.append(
                    f"Link Notice: '{node}:{i['intf']}' shows LOWERLAYERDOWN because its peer '{peer[0]}:{peer[1]}' is DOWN."
                )

            if i.get("qdisc"):
                observations.append(
                    f"Anomaly: Interface '{i['intf']}' on '{node}' has an active QoS netem impairment ({i['qdisc']})."
                )

            expected_net = _infer_expected_subnet(node, i["intf"])
            gw_ip = _find_gateway_ip(node, i["intf"])
            if i["ips"] and expected_net:
                curr_iface = ipaddress.ip_interface(i["ips"][0])
                if curr_iface.network != expected_net:
                    observations.append(
                        f"Anomaly: '{node}:{i['intf']}' has IP '{i['ips'][0]}', which does not belong to attached LAN subnet '{expected_net}' (local router gateway is {gw_ip})."
                    )

        obs_str = ("\n" + "\n".join(observations)) if observations else "\n[STATUS OK]: All interfaces on this node are UP and subnet-aligned."
        res = f"=== Interfaces on {node} ({_get_node_role(node)}) ===\n" + "\n".join(lines) + obs_str
        MEMORY.read_cache[cache_key] = res
        return res


@tool
def get_routing_table(node: str) -> str:
    """Inspects the IPv4 routing table, LLDP neighbor gateway/transit IPs, and active firewall drops on a node."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    cache_key = ("get_routing_table", node, MEMORY.state_epoch)
    if cache_key in MEMORY.read_cache:
        return (
            f"[ANTI-LOOP NOTICE]: You already inspected the routing table on '{node}' in this state:\n"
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
                anomalies.append(f"Anomaly: Interface '{node}:{i['intf']}' is administratively DOWN.")
            elif "LOWERLAYERDOWN" in i["state"]:
                peer = peer_map.get(f"{node}:{i['intf']}")
                if peer:
                    anomalies.append(f"Anomaly: '{node}:{i['intf']}' is LOWERLAYERDOWN because peer '{peer[0]}:{peer[1]}' is DOWN.")

        if role == "End-Host" and intfs:
            gw = _find_gateway_ip(node, intfs[0]["intf"])
            neighbor_info.append(f"Attached LAN Router Gateway IP on '{intfs[0]['intf']}': {gw}")
            if "default" not in routes and gw:
                anomalies.append(f"Anomaly: End-host '{node}' is missing its default gateway route (gateway IP is {gw}).")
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
                    f"Peer Router '{other_r}': next-hop transit IP from '{node}' is '{nh}' | Subnets attached to '{other_r}': {other_subnets}"
                )
            for missing_net, nh_ip, owner_r in _get_missing_router_routes(node):
                anomalies.append(
                    f"Anomaly: Router '{node}' has no route to remote subnet '{missing_net}' (attached to '{owner_r}', next-hop IP is '{nh_ip}')."
                )

            fw_drops = _has_firewall_drops(node)
            if fw_drops:
                anomalies.append(f"Anomaly: Router '{node}' has active iptables firewall DROP rule(s): {fw_drops}.")

        info_block = ("\n--- LLDP Neighbor & Topology Context ---\n" + "\n".join(neighbor_info)) if neighbor_info else ""
        anom_block = ("\n" + "\n".join(anomalies)) if anomalies else "\n[ROUTING STATUS OK]: No missing routes on this node."
        res = f"=== Routing Table on {node} ({role}) ===\n{routes if routes else '(empty)'}{info_block}{anom_block}"
        MEMORY.read_cache[cache_key] = res
        return res


@tool
def get_firewall_rules(node: str) -> str:
    """Inspects Layer-4 iptables firewall filter rules (INPUT, FORWARD, OUTPUT) on a node."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    with CMD_LOCK:
        rules = NET[node].cmd("iptables -S").strip()
        drops = _has_firewall_drops(node)
        if drops:
            return f"=== Firewall Rules on {node} ===\n{rules}\nAnomaly: Active packet-dropping rule(s) on '{node}': {drops}."
        return f"=== Firewall Rules on {node} ===\n{rules}\n[STATUS OK]: No blocking firewall rules on '{node}'."


@tool
def manage_firewall_rule(node: str, action: Literal["flush", "allow_all"]) -> str:
    """Flushes blocking iptables firewall rules on a router or host to restore blocked traffic."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    sig = f"fw_flush:{node}"
    if sig in MEMORY.successful_writes:
        return f"[ANTI-LOOP BLOCK]: Firewall rules on '{node}' were already flushed. Test connectivity with `run_ping`."

    with CMD_LOCK:
        NET[node].cmd("iptables -F")
        NET[node].cmd("iptables -P INPUT ACCEPT && iptables -P FORWARD ACCEPT && iptables -P OUTPUT ACCEPT")
        MEMORY.record_write(sig, f"Flushed iptables firewall rules on {node}")
        rules = NET[node].cmd("iptables -S").strip()

    return f"Flushed blocking iptables rules on '{node}'.\nCurrent rules:\n{rules}\nVerify connectivity with `run_ping`."


@tool
def inspect_link_qos(node: str, interface: str = "") -> str:
    """Inspects Linux Traffic Control (tc qdisc) queuing disciplines on a node's interfaces for latency or packet loss rules."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    with CMD_LOCK:
        intfs = _parse_node_interfaces(node)
        lines = []
        anomalies = []
        for i in intfs:
            if interface and i["intf"] != interface:
                continue
            q_out = NET[node].cmd(f"tc qdisc show dev {i['intf']}").strip()
            lines.append(f"- {node}:{i['intf']}: {q_out}")
            if "netem" in q_out:
                anomalies.append(f"Anomaly: Interface '{i['intf']}' on '{node}' has an active `tc netem` impairment ({q_out}).")
        anom_str = ("\n" + "\n".join(anomalies)) if anomalies else "\n[QOS STATUS OK]: No artificial delay/loss qdiscs on this node."
        return f"=== Link QoS (tc qdisc) on {node} ===\n" + "\n".join(lines) + anom_str


@tool
def reset_link_qos(node: str, interface: str) -> str:
    """Removes artificial tc netem delay, jitter, or packet-loss impairments from an interface."""
    if not NET or node not in NET:
        return f"Error: Node '{node}' does not exist."
    if _get_node_role(node) == "L2-Switch":
        return f"[REJECTED]: '{node}' is an L2-Switch."

    MEMORY.turn_count += 1
    clean_intf = interface.split("@")[0].strip()
    sig = f"qos_reset:{node}:{clean_intf}"
    if sig in MEMORY.successful_writes:
        return f"[ANTI-LOOP BLOCK]: QoS on '{node}:{clean_intf}' was already reset. Verify with `run_ping`."

    with CMD_LOCK:
        NET[node].cmd(f"tc qdisc del dev {clean_intf} root 2>/dev/null")
        MEMORY.record_write(sig, f"Cleared tc netem QoS impairment on {node}:{clean_intf}")
        q_out = NET[node].cmd(f"tc qdisc show dev {clean_intf}").strip()

    return f"Cleared tc netem impairment on '{node}:{clean_intf}'.\nCurrent qdisc: {q_out}\nVerify connectivity with `run_ping`."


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
        return f"[ANTI-LOOP BLOCK]: '{node}:{clean_intf}' was already brought UP."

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

        other_down = [i["intf"] for i in _parse_node_interfaces(node) if i["state"] == "DOWN"]
        if other_down:
            follow_up = f"Observation: Interface '{other_down[0]}' on '{node}' is still DOWN."
        elif role == "Router":
            missing = _get_missing_router_routes(node)
            if missing:
                m_net, nh_ip, _ = missing[0]
                follow_up = f"Observation: Router '{node}' currently lacks a route to remote subnet '{m_net}' (next-hop '{nh_ip}')."
            elif MEMORY.is_global_audit:
                rem = _scan_global_anomalies()
                follow_up = f"Remaining network observations: {rem[0]}" if rem else "All interfaces are UP. Run `audit_network_health` to verify end-to-end reachability."
            else:
                follow_up = f"Verify connectivity between '{MEMORY.active_src}' and '{MEMORY.active_dst}' using `run_ping`."
        elif MEMORY.is_global_audit:
            rem = _scan_global_anomalies()
            follow_up = f"Remaining network observations: {rem[0]}" if rem else "All interfaces are UP. Run `audit_network_health` to verify end-to-end reachability."
        else:
            follow_up = f"Verify connectivity between '{MEMORY.active_src}' and '{MEMORY.active_dst}' using `run_ping`."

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
            return f"[ANTI-LOOP BLOCK]: Interface '{node}:{clean_intf}' ALREADY has IP '{ip_cidr}' configured!"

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
        f"Observation: Flushing the IP cleared the default gateway on '{node}' (local LAN router gateway IP is {gw})."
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
                hint = f" Missing remote subnet on '{node}' is '{missing[0][0]}'." if missing else ""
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

        for line in existing_routes.splitlines():
            if line.startswith(target) and f"via {hop_ip}" in line:
                return f"[ANTI-LOOP BLOCK]: Route '{target} via {hop_ip}' ALREADY exists in '{node}'s routing table!"

        sig = f"route:{node}:{target}:{hop_ip}"
        err = NET[node].cmd(f"ip route replace {target} via {hop_ip}").strip()
        if err:
            return f"Kernel rejected route on '{node}': {err}. Ensure the outgoing interface on '{node}' is UP first!"

        MEMORY.record_write(sig, f"Added route {target} via {hop_ip} on {node}")
        routes = NET[node].cmd("ip -c=never route show").strip()

        if MEMORY.is_global_audit:
            rem = _scan_global_anomalies()
            next_msg = f"Remaining network observations: {rem[0]}" if rem else "All anomalies resolved. Run `audit_network_health` to verify."
        else:
            next_msg = f"Verify connectivity between '{MEMORY.active_src}' and '{MEMORY.active_dst}' using `run_ping`."

    return (
        f"Added route `{target} via {hop_ip}` on '{node}'.\n"
        f"Updated routing table on '{node}':\n{routes}\n"
        f"{next_msg}"
    )


@tool
def audit_network_health() -> str:
    """Tests end-to-end connectivity across End-Hosts and summarizes node states across the topology."""
    if not NET:
        return "Error: Network not initialized."
    MEMORY.turn_count += 1
    MEMORY.is_global_audit = True

    with CMD_LOCK:
        end_hosts = [h for h in NET.hosts if _get_node_role(h.name) == "End-Host"]
        if len(end_hosts) < 2:
            return "Fewer than 2 end-hosts found."

        all_anomalies = _scan_global_anomalies()

        src = end_hosts[0]
        failed_pairs = []
        for dst in end_hosts[1:]:
            dst_intfs = _parse_node_interfaces(dst.name)
            dst_ip = dst_intfs[0]["ips"][0].split("/")[0] if (dst_intfs and dst_intfs[0]["ips"]) else dst.IP()
            out = src.cmd(f"ping -c 10 -i 0.1 -W 1 {dst_ip}").strip()
            loss_match = re.search(r"(\d+(?:\.\d+)?)% packet loss", out)
            loss_pct = float(loss_match.group(1)) if loss_match else 100.0
            if loss_pct > MAX_PACKET_LOSS_PCT:
                failed_pairs.append(f"{src.name}->{dst.name}({dst_ip}, loss={loss_pct:.0f}%)")

        if not all_anomalies and not failed_pairs:
            return f"[NETWORK HEALTHY]: All routers and end-hosts are UP and all host pairs are within acceptable packet loss (<= {MAX_PACKET_LOSS_PCT:.0f}%)! Make ZERO changes and finish immediately."
        report_lines = []
        if failed_pairs:
            report_lines.append(f"Failed Host Pings: {', '.join(failed_pairs)}")
        if all_anomalies:
            report_lines.append(f"Telemetry Observations Across Topology ({len(all_anomalies)} total):")
            for a in all_anomalies:
                report_lines.append(f"  - {a}")
            report_lines.append(
                "\nRemediate each observation above one at a time using the appropriate remediation tool until `audit_network_health` reports `[NETWORK HEALTHY]`."
            )
        return "[NETWORK FAULTS DETECTED]:\n" + "\n".join(report_lines)


AGENT_TOOLS = [
    get_topology_summary,
    audit_network_health,
    run_ping,
    run_traceroute,
    get_node_interfaces,
    get_routing_table,
    get_firewall_rules,
    inspect_link_qos,
    set_interface_state,
    configure_interface_ip,
    manage_route,
    manage_firewall_rule,
    reset_link_qos,
]