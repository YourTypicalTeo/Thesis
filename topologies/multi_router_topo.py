from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSBridge


def build_multi_router_network() -> Mininet:
    """
    Builds and starts the 2-LAN, 2-Router Mininet reference topology:
      - LAN 1 (10.0.1.0/24, Switch s1): h1 (10.0.1.10/24), h2 (10.0.1.20/24), r1-eth1 (10.0.1.1/24)
      - LAN 2 (10.0.2.0/24, Switch s2): h3 (10.0.2.10/24), h4 (10.0.2.20/24), r2-eth1 (10.0.2.1/24)
      - WAN Link (192.168.100.0/30): r1-eth2 (192.168.100.1/30) <-> r2-eth2 (192.168.100.2/30)
    """
    setLogLevel("warning")
    net = Mininet(switch=OVSBridge, controller=None)

    # End-Hosts
    h1 = net.addHost("h1", ip="10.0.1.10/24")
    h2 = net.addHost("h2", ip="10.0.1.20/24")
    h3 = net.addHost("h3", ip="10.0.2.10/24")
    h4 = net.addHost("h4", ip="10.0.2.20/24")

    # Routers (Linux hosts with ip_forward=1)
    r1 = net.addHost("r1", ip="10.0.1.1/24")
    r2 = net.addHost("r2", ip="10.0.2.1/24")

    # L2 Switches
    s1 = net.addSwitch("s1")
    s2 = net.addSwitch("s2")

    # LAN 1 Links
    net.addLink(h1, s1, intfName1="h1-eth0")
    net.addLink(h2, s1, intfName1="h2-eth0")
    net.addLink(r1, s1, intfName1="r1-eth1")

    # LAN 2 Links
    net.addLink(h3, s2, intfName1="h3-eth0")
    net.addLink(h4, s2, intfName1="h4-eth0")
    net.addLink(r2, s2, intfName1="r2-eth1")

    # WAN Router-to-Router Link
    net.addLink(r1, r2, intfName1="r1-eth2", intfName2="r2-eth2")

    net.start()

    # Configure WAN interfaces and enable IPv4 forwarding on routers
    r1.cmd("ip addr flush dev r1-eth1 && ip addr add 10.0.1.1/24 dev r1-eth1 && ip link set r1-eth1 up")
    r1.cmd("ip addr flush dev r1-eth2 && ip addr add 192.168.100.1/30 dev r1-eth2 && ip link set r1-eth2 up")
    r1.cmd("sysctl -w net.ipv4.ip_forward=1")

    r2.cmd("ip addr flush dev r2-eth1 && ip addr add 10.0.2.1/24 dev r2-eth1 && ip link set r2-eth1 up")
    r2.cmd("ip addr flush dev r2-eth2 && ip addr add 192.168.100.2/30 dev r2-eth2 && ip link set r2-eth2 up")
    r2.cmd("sysctl -w net.ipv4.ip_forward=1")

    # Default gateways on End-Hosts
    h1.cmd("ip route replace default via 10.0.1.1")
    h2.cmd("ip route replace default via 10.0.1.1")
    h3.cmd("ip route replace default via 10.0.2.1")
    h4.cmd("ip route replace default via 10.0.2.1")

    # Static routes across WAN on Routers
    r1.cmd("ip route replace 10.0.2.0/24 via 192.168.100.2")
    r2.cmd("ip route replace 10.0.1.0/24 via 192.168.100.1")

    return net


# Alias for backward compatibility if any script calls start_multi_router_network
start_multi_router_network = build_multi_router_network