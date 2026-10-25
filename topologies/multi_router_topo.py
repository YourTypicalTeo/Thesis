from mininet.net import Mininet
from mininet.node import Node, OVSBridge
from mininet.log import setLogLevel, info

class LinuxRouter(Node):
    """Κόμβος Mininet με ενεργοποιημένο το IPv4 forwarding (Layer-3 Router)."""
    def config(self, **params):
        super(LinuxRouter, self).config(**params)
        self.cmd("sysctl -w net.ipv4.ip_forward=1")

    def terminate(self):
        self.cmd("sysctl -w net.ipv4.ip_forward=0")
        super(LinuxRouter, self).terminate()

def build_reference_network() -> Mininet:
    """Χτίζει την Τοπολογία Αναφοράς Πολλαπλών Υποδικτύων του Κεφαλαίου 3."""
    net = Mininet(switch=OVSBridge, controller=None)

    # 1. Δρομολογητές (r1, r2)
    r1 = net.addHost("r1", cls=LinuxRouter, ip="10.0.1.1/24")
    r2 = net.addHost("r2", cls=LinuxRouter, ip="10.0.2.1/24")

    # 2. Μεταγωγείς (s1 για LAN 1, s2 για LAN 2)
    s1 = net.addSwitch("s1")
    s2 = net.addSwitch("s2")

    # 3. Τερματικοί Κόμβοι (LAN 1: 10.0.1.0/24 | LAN 2: 10.0.2.0/24)
    h1 = net.addHost("h1", ip="10.0.1.10/24", defaultRoute="via 10.0.1.1")
    h2 = net.addHost("h2", ip="10.0.1.20/24", defaultRoute="via 10.0.1.1")
    h3 = net.addHost("h3", ip="10.0.2.10/24", defaultRoute="via 10.0.2.1")
    h4 = net.addHost("h4", ip="10.0.2.20/24", defaultRoute="via 10.0.2.1")

    # 4. Συνδέσεις LAN 1
    net.addLink(h1, s1, intfName1="h1-eth0", intfName2="s1-eth1")
    net.addLink(h2, s1, intfName1="h2-eth0", intfName2="s1-eth2")
    net.addLink(r1, s1, intfName1="r1-eth1", intfName2="s1-eth3", params1={"ip": "10.0.1.1/24"})

    # 5. Συνδέσεις LAN 2
    net.addLink(h3, s2, intfName1="h3-eth0", intfName2="s2-eth1")
    net.addLink(h4, s2, intfName1="h4-eth0", intfName2="s2-eth2")
    net.addLink(r2, s2, intfName1="r2-eth1", intfName2="s2-eth3", params1={"ip": "10.0.2.1/24"})

    # 6. Ζεύξη Κορμού WAN μεταξύ r1 και r2 (192.168.100.0/30)
    net.addLink(
        r1, r2,
        intfName1="r1-eth2", intfName2="r2-eth2",
        params1={"ip": "192.168.100.1/30"},
        params2={"ip": "192.168.100.2/30"},
    )

    net.start()

    # 7. Κανόνες Στατικής Δρομολόγησης (Πίνακας 3.4)
    r1.cmd("ip route add 10.0.2.0/24 via 192.168.100.2 dev r1-eth2")
    r2.cmd("ip route add 10.0.1.0/24 via 192.168.100.1 dev r2-eth2")

    return net

if __name__ == "__main__":
    setLogLevel("info")
    net = build_reference_network()
    info("\n*** Έλεγχος συνδεσιμότητας (pingAll) σε όλη την τοπολογία:\n")
    net.pingAll()
    net.stop()
