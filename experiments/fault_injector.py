from typing import Dict, Tuple
from mininet.net import Mininet


def inject_fault(net: Mininet, scenario_id: str) -> Tuple[str, str]:
    """
    Εισάγει προγραμματιστικά τη βλάβη που αντιστοιχεί στο scenario_id (F1-F7)
    και επιστρέφει (Περιγραφή Βλάβης, Operator Prompt).
    """
    scenarios: Dict[str, callable] = {
        "F1": _fault_f1,
        "F2": _fault_f2,
        "F3": _fault_f3,
        "F4": _fault_f4,
        "F5": _fault_f5,
        "F6": _fault_f6,
        "F7": _fault_f7,
    }

    scenario_id = scenario_id.upper()
    if scenario_id not in scenarios:
        raise ValueError(f"Unknown scenario '{scenario_id}'. Valid options: {list(scenarios.keys())}")

    return scenarios[scenario_id](net)


def _fault_f1(net: Mininet) -> Tuple[str, str]:
    """F1: Αστοχία Διεπαφής Τερματικού (h2-eth0 DOWN)"""
    net["h2"].cmd("ip link set dev h2-eth0 down")
    desc = "F1: Host interface h2-eth0 set to DOWN"
    prompt = "Host h1 (10.0.1.10) cannot communicate with host h2 (10.0.1.20) in LAN 1. Diagnose and fix the fault."
    return desc, prompt


def _fault_f2(net: Mininet) -> Tuple[str, str]:
    """F2: Αστοχία Ζεύξης Κορμού WAN (r1-eth2 DOWN)"""
    net["r1"].cmd("ip link set dev r1-eth2 down")
    desc = "F2: WAN transit interface r1-eth2 on router r1 set to DOWN"
    prompt = "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10) in LAN 2. Diagnose and restore connectivity."
    return desc, prompt


def _fault_f3(net: Mininet) -> Tuple[str, str]:
    """F3: Λανθασμένο Υποδίκτυο Host (h1 IP misconfigured to 10.0.99.10/24)"""
    net["h1"].cmd("ip addr flush dev h1-eth0")
    net["h1"].cmd("ip addr add 10.0.99.10/24 dev h1-eth0")
    desc = "F3: Host h1 configured with wrong subnet IP (10.0.99.10/24 instead of 10.0.1.10/24) and lost default gateway"
    prompt = (
        "Host h1 (which should have IP 10.0.1.10/24 and gateway 10.0.1.1) cannot reach host h3 (10.0.2.10). "
        "Inspect h1's configuration, fix any IP or routing issues, and verify connectivity."
    )
    return desc, prompt


def _fault_f4(net: Mininet) -> Tuple[str, str]:
    """F4: Απώλεια Default Gateway στον κόμβο h1"""
    net["h1"].cmd("ip route del default")
    desc = "F4: Default gateway deleted on host h1"
    prompt = (
        "Host h1 (10.0.1.10) can ping h2 (10.0.1.20) in the same subnet, "
        "but cannot reach h3 (10.0.2.10) in the remote subnet. Diagnose and fix the issue."
    )
    return desc, prompt


def _fault_f5(net: Mininet) -> Tuple[str, str]:
    """F5: Απώλεια Static Route Προώθησης στον δρομολογητή r1"""
    net["r1"].cmd("ip route del 10.0.2.0/24")
    desc = "F5: Static route to 10.0.2.0/24 via 192.168.100.2 deleted from router r1"
    prompt = "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10). Diagnose the routing path and fix the fault."
    return desc, prompt


def _fault_f6(net: Mininet) -> Tuple[str, str]:
    """F6: Απώλεια Διαδρομής Επιστροφής (Return Route) στον δρομολογητή r2"""
    net["r2"].cmd("ip route del 10.0.1.0/24")
    desc = "F6: Return static route to 10.0.1.0/24 via 192.168.100.1 deleted from router r2"
    prompt = "Host h1 (10.0.1.10) experiences 100% packet loss when pinging host h4 (10.0.2.20). Check the routers and fix the fault."
    return desc, prompt


def _fault_f7(net: Mininet) -> Tuple[str, str]:
    """F7: Σύνθετη Διπλή Βλάβη (h3-eth0 DOWN ΚΑΙ απώλεια route στον r1)"""
    net["r1"].cmd("ip route del 10.0.2.0/24")
    net["h3"].cmd("ip link set dev h3-eth0 down")
    desc = "F7 (Compound): Static route 10.0.2.0/24 missing on r1 AND interface h3-eth0 is DOWN on h3"
    prompt = (
        "Host h1 (10.0.1.10) cannot reach host h3 (10.0.2.10). "
        "Note: There may be more than one fault across the network path. Diagnose, fix all issues, and verify with ping."
    )
    return desc, prompt