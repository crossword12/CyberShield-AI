
import subprocess
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "red_team"

TSHARK = Path(
    r"C:\Program Files\Wireshark\tshark.exe"
)

PCAP = DATA / "network_traffic.pcap"
PACKETS_CSV = DATA / "network_packets.csv"
SESSIONS_CSV = DATA / "network_sessions.csv"

# Extraction hors ligne des paquets DNS
command = [
    str(TSHARK),
    "-n",
    "-r", str(PCAP),
    "-Y", "dns",
    "-T", "fields",
    "-E", "header=y",
    "-E", "separator=,",
    "-E", "quote=d",
    "-E", "occurrence=f",
    "-e", "frame.time_relative",
    "-e", "frame.len",
    "-e", "ip.src",
    "-e", "ip.dst",
    "-e", "dns.id",
    "-e", "dns.flags.response"
]

result = subprocess.run(
    command,
    capture_output=True,
    text=True,
    encoding="utf-8",
    check=True
)

PACKETS_CSV.write_text(
    result.stdout,
    encoding="utf-8"
)

# Chargement des donnees extraites
df = pd.read_csv(PACKETS_CSV)

df.columns = [
    "time",
    "length",
    "source",
    "destination",
    "dns_id",
    "is_response"
]

df["is_response"] = (
    df["is_response"]
    .astype(str)
    .str.lower()
    .map({
        "0": 0,
        "1": 1,
        "false": 0,
        "true": 1,
        "0x0": 0,
        "0x1": 1
    })
)

assert not df.isna().any().any()

# Identification du client pour chaque echange
df["client_ip"] = np.where(
    df["is_response"] == 1,
    df["destination"],
    df["source"]
)

# Verification de la correspondance requete-reponse
queries = df[df["is_response"] == 0]
responses = df[df["is_response"] == 1]

keys = ["client_ip", "dns_id"]

assert not queries.duplicated(keys).any()
assert not responses.duplicated(keys).any()

assert set(map(tuple, responses[keys].to_numpy())).issubset(
    set(map(tuple, queries[keys].to_numpy()))
)

# Agregation des caracteristiques par session
sessions = df.groupby("client_ip").agg(
    total_packets=("length", "count"),
    dns_responses=("is_response", "sum"),
    total_bytes=("length", "sum"),
    mean_packet_size=("length", "mean"),
    start_time=("time", "min"),
    end_time=("time", "max")
).reset_index()

sessions["dns_queries"] = (
    sessions["total_packets"] -
    sessions["dns_responses"]
)

sessions["unanswered_queries"] = (
    sessions["dns_queries"] -
    sessions["dns_responses"]
)

sessions["response_rate"] = (
    sessions["dns_responses"] /
    sessions["dns_queries"]
)

sessions["duration_seconds"] = (
    sessions["end_time"] -
    sessions["start_time"]
)

sessions = sessions.drop(
    columns=["start_time", "end_time"]
)

# Ajout des etiquettes de reference
ground_truth = pd.read_csv(
    DATA / "network_ground_truth.csv"
)

sessions = sessions.merge(
    ground_truth,
    on="client_ip",
    how="outer",
    validate="one_to_one"
)

# Validation
assert len(sessions) == 100
assert not sessions.isna().any().any()
assert sessions["unanswered_queries"].ge(0).all()
assert sessions["response_rate"].between(0, 1).all()

sessions.to_csv(SESSIONS_CSV, index=False)

# Affichage des resultats
print("=" * 50)
print("ANALYSE AUTOMATISEE DU TRAFIC DNS")
print("=" * 50)

print("Paquets extraits :", len(df))
print("Requetes DNS :", sessions["dns_queries"].sum())
print("Reponses DNS :", sessions["dns_responses"].sum())
print(
    "Requetes sans reponse :",
    sessions["unanswered_queries"].sum()
)

print("Sessions analysees :", len(sessions))
print("Sessions normales :", (sessions["label"] == 0).sum())
print("Sessions suspectes :", (sessions["label"] == 1).sum())
print("Valeurs manquantes :", sessions.isna().sum().sum())
print("Validation : OK")

print("\nApercu des donnees :")
print(sessions.head().to_string(index=False))

print("\nFichiers generes :")
print(PACKETS_CSV.name)
print(SESSIONS_CSV.name)
print("=" * 50)
