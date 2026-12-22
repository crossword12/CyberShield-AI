
import csv
import random
from pathlib import Path
from datetime import datetime, timezone

from scapy.all import (
    Ether, IP, UDP, DNS, DNSQR, DNSRR, wrpcap
)

rng = random.Random(42)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "red_team"

DATA.mkdir(parents=True, exist_ok=True)

PCAP = DATA / "network_traffic.pcap"
GROUND_TRUTH = DATA / "network_ground_truth.csv"

SERVER_IP = "198.51.100.53"
SERVER_MAC = "02:00:00:00:ff:01"

base_time = datetime(
    2026, 12, 21, 10, 0, 0,
    tzinfo=timezone.utc
).timestamp()

packets = []
ground_truth = []

labels = [0] * 75 + [1] * 25
rng.shuffle(labels)

query_count = 0
response_count = 0

for index, label in enumerate(labels, start=1):

    session_id = f"NET-{index:03d}"
    client_ip = f"192.0.2.{index}"
    client_mac = f"02:00:00:00:00:{index:02x}"

    current_time = base_time + index * 60

    if label == 0:
        total_queries = rng.randint(2, 8)
        missing = rng.randint(0, min(3, total_queries))
        intervals = (0.5, 2.5)
    else:
        total_queries = rng.randint(6, 16)
        missing = rng.randint(2, min(8, total_queries))
        intervals = (0.15, 1.2)

    unanswered = set(
        rng.sample(range(total_queries), missing)
    )

    for j in range(total_queries):

        current_time += rng.uniform(*intervals)

        dns_id = index * 100 + j
        source_port = rng.randint(49152, 65535)
        domain = f"service{rng.randint(1, 20)}.example.test."

        question = DNSQR(qname=domain, qtype="A")

        query = (
            Ether(
                src=client_mac,
                dst=SERVER_MAC
            )
            / IP(src=client_ip, dst=SERVER_IP)
            / UDP(sport=source_port, dport=53)
            / DNS(
                id=dns_id,
                rd=1,
                qd=question
            )
        )

        query.time = current_time

        packets.append(query)
        query_count += 1

        if j not in unanswered:

            response = (
                Ether(
                    src=SERVER_MAC,
                    dst=client_mac
                )
                / IP(src=SERVER_IP, dst=client_ip)
                / UDP(sport=53, dport=source_port)
                / DNS(
                    id=dns_id,
                    qr=1,
                    rd=1,
                    ra=1,
                    qd=DNSQR(qname=domain),
                    an=DNSRR(
                        rrname=domain,
                        type="A",
                        ttl=300,
                        rdata="203.0.113.10"
                    )
                )
            )

            response.time = (
                current_time + rng.uniform(0.02, 0.10)
            )

            packets.append(response)
            response_count += 1

    ground_truth.append({
        "session_id": session_id,
        "client_ip": client_ip,
        "label": label
    })

# Tri chronologique des paquets
packets.sort(key=lambda packet: float(packet.time))

# Ecriture hors ligne du fichier PCAP
wrpcap(str(PCAP), packets)

# Ecriture des etiquettes de reference
with GROUND_TRUTH.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["session_id", "client_ip", "label"]
    )

    writer.writeheader()
    writer.writerows(ground_truth)

print("=" * 50)
print("SCENARIO 02 - TRAFIC DNS SYNTHETIQUE")
print("=" * 50)
print("Sessions normales :", labels.count(0))
print("Sessions suspectes :", labels.count(1))
print("Requetes DNS :", query_count)
print("Reponses DNS :", response_count)
print("Total des paquets :", len(packets))
print("Fichier PCAP :", PCAP.name)
print("Etiquettes :", GROUND_TRUTH.name)
print("Aucun paquet transmis sur le reseau.")
print("=" * 50)
