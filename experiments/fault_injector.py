from typing import Any, Callable, Dict, List
from mininet.net import Mininet


def _fault_f1(net: Mininet) -> str:
    """F1: Bring down host h2 interface h2-eth0 (L2 local LAN failure)."""
    net["h2"].cmd("ip link set dev h2-eth0 down")
    return "F1: Host interface h2-eth0 set to DOWN"


def _fault_f2(net: Mininet) -> str:
    """F2: Bring down WAN transit interface r1-eth2 on router r1."""
    net["r1"].cmd("ip link set dev r1-eth2 down")
    return "F2: WAN transit interface r1-eth2 on router r1 set to DOWN"


def _fault_f3(net: Mininet) -> str:
    """F3: Configure wrong subnet IP on h1 (flushes default gateway too)."""
    net["h1"].cmd("ip addr flush dev h1-eth0")
    net["h1"].cmd("ip addr add 10.0.99.10/24 dev h1-eth0")
    return "F3: Host h1 configured with wrong subnet IP (10.0.99.10/24 instead of 10.0.1.10/24) and lost default gateway"


def _fault_f4(net: Mininet) -> str:
    """F4: Delete default gateway on host h1."""
    net["h1"].cmd("ip route del default")
    return "F4: Default gateway deleted on host h1"


def _fault_f5(net: Mininet) -> str:
    """F5: Delete forward static route to LAN 2 on router r1."""
    net["r1"].cmd("ip route del 10.0.2.0/24")
    return "F5: Static route to 10.0.2.0/24 via 192.168.100.2 deleted from router r1"


def _fault_f6(net: Mininet) -> str:
    """F6: Delete return static route to LAN 1 on router r2 (asymmetric routing)."""
    net["r2"].cmd("ip route del 10.0.1.0/24")
    return "F6: Return static route to 10.0.1.0/24 via 192.168.100.1 deleted from router r2"


def _fault_f7(net: Mininet) -> str:
    """F7: Compound fault - delete static route on r1 AND bring down h3-eth0 on h3."""
    net["r1"].cmd("ip route del 10.0.2.0/24")
    net["h3"].cmd("ip link set dev h3-eth0 down")
    return "F7 (Compound): Static route 10.0.2.0/24 missing on r1 AND interface h3-eth0 is DOWN on h3"


def _fault_f8(net: Mininet) -> str:
    """F8: Layer-4 Firewall/ACL blockade - drop forwarded ICMP traffic on router r1."""
    net["r1"].cmd("iptables -F FORWARD")
    net["r1"].cmd("iptables -I FORWARD 1 -p icmp -j DROP")
    return "F8 (Firewall ACL): iptables FORWARD DROP rule blocking ICMP traffic on router r1"


def _fault_f9(net: Mininet) -> str:
    """F9: QoS / Link impairment - inject 60% packet loss and 350ms delay on WAN link r1-eth2."""
    net["r1"].cmd("tc qdisc del dev r1-eth2 root 2>/dev/null")
    net["r1"].cmd("tc qdisc add dev r1-eth2 root netem delay 350ms loss 60%")
    return "F9 (QoS Degradation): tc netem 350ms delay and 60% packet loss on WAN interface r1-eth2"


SCENARIO_FUNCTIONS: Dict[str, Callable[[Mininet], str]] = {
    "F1": _fault_f1,
    "F2": _fault_f2,
    "F3": _fault_f3,
    "F4": _fault_f4,
    "F5": _fault_f5,
    "F6": _fault_f6,
    "F7": _fault_f7,
    "F8": _fault_f8,
    "F9": _fault_f9,
}

BENCHMARK_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "F1",
        "src": "h1",
        "dst_ip": "10.0.1.20",
        "description": "Host interface h2-eth0 set to DOWN",
        "prompt": "Host h1 (10.0.1.10) cannot reach host h2 (10.0.1.20) on the same LAN. Diagnose and fix the network fault.",
    },
    {
        "id": "F2",
        "src": "h1",
        "dst_ip": "10.0.2.10",
        "description": "WAN transit interface r1-eth2 on router r1 set to DOWN",
        "prompt": "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10). Diagnose and fix the network fault.",
    },
    {
        "id": "F3",
        "src": "h1",
        "dst_ip": "10.0.2.10",
        "description": "Host h1 configured with wrong subnet IP (10.0.99.10/24 instead of 10.0.1.10/24) and lost default gateway",
        "prompt": "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10). Diagnose and fix the network fault.",
    },
    {
        "id": "F4",
        "src": "h1",
        "dst_ip": "10.0.2.10",
        "description": "Default gateway deleted on host h1",
        "prompt": "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10). Diagnose and fix the network fault.",
    },
    {
        "id": "F5",
        "src": "h1",
        "dst_ip": "10.0.2.10",
        "description": "Static route to 10.0.2.0/24 via 192.168.100.2 deleted from router r1",
        "prompt": "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10). Diagnose and fix the network fault.",
    },
    {
        "id": "F6",
        "src": "h1",
        "dst_ip": "10.0.2.20",
        "description": "Return static route to 10.0.1.0/24 via 192.168.100.1 deleted from router r2",
        "prompt": "Host h1 (10.0.1.10) cannot reach host h4 (10.0.2.20). Diagnose and fix the network fault.",
    },
    {
        "id": "F7",
        "src": "h1",
        "dst_ip": "10.0.2.10",
        "description": "Static route 10.0.2.0/24 missing on r1 AND interface h3-eth0 is DOWN on h3",
        "prompt": "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10). Diagnose and fix all network faults preventing connectivity.",
    },
    {
        "id": "F8",
        "src": "h1",
        "dst_ip": "10.0.2.10",
        "description": "Firewall ACL (iptables FORWARD DROP) blocking traffic on router r1",
        "prompt": "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10) even though links appear up. Diagnose and fix any routing or firewall issues.",
    },
    {
        "id": "F9",
        "src": "h1",
        "dst_ip": "10.0.2.10",
        "description": "WAN Link QoS Degradation (350ms latency & 60% packet loss via tc netem on r1-eth2)",
        "prompt": "Host h1 (10.0.1.10) experiences severe packet loss and high latency (>300ms) reaching host h3 (10.0.2.10). Diagnose and fix the link QoS impairment.",
    },
]


def inject_fault(net: Mininet, fault_id: str) -> str:
    """Injects the specified fault scenario (F1-F9) into the live Mininet network."""
    key = fault_id.upper().strip()
    if key not in SCENARIO_FUNCTIONS:
        raise ValueError(f"Unknown fault ID '{fault_id}'. Valid IDs: {list(SCENARIO_FUNCTIONS.keys())}")
    return SCENARIO_FUNCTIONS[key](net)