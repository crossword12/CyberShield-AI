
import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from collections import Counter

rng = random.Random(42)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "red_team" / "login_events.csv"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

events = []

start_time = datetime(
    2026, 12, 21, 9, 0, 0, tzinfo=timezone.utc
)

session_labels = [0] * 75 + [1] * 25
rng.shuffle(session_labels)

for index, label in enumerate(session_labels, start=1):

    session_id = f"SESSION-{index:03d}"
    username = f"user_{rng.randint(1, 30):03d}"
    source_ip = f"192.0.2.{rng.randint(1, 100)}"

    timestamp = start_time + timedelta(minutes=index * 10)

    if label == 0:
        attempts = rng.randint(1, 6)
        failed = rng.randint(0, min(4, attempts))
        intervals = (8, 90)
    else:
        attempts = rng.randint(4, 12)
        failed = rng.randint(max(3, attempts - 3), attempts)
        intervals = (2, 45)

    outcomes = (
        ["FAILED"] * failed
        + ["SUCCESS"] * (attempts - failed)
    )

    rng.shuffle(outcomes)

    for attempt, status in enumerate(outcomes, start=1):

        timestamp += timedelta(
            seconds=rng.randint(*intervals)
        )

        events.append({
            "session_id": session_id,
            "timestamp": timestamp.isoformat(),
            "source_ip": source_ip,
            "username": username,
            "attempt": attempt,
            "status": status,
            "label": label
        })

fields = [
    "session_id",
    "timestamp",
    "source_ip",
    "username",
    "attempt",
    "status",
    "label"
]

with OUTPUT.open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    writer.writerows(events)

counts = Counter(event["status"] for event in events)

print("=" * 50)
print("SCENARIO 01 - AUTHENTIFICATION SIMULEE")
print("=" * 50)
print("Sessions normales  :", session_labels.count(0))
print("Sessions suspectes :", session_labels.count(1))
print("Total des sessions :", len(session_labels))
print("Total des evenements :", len(events))
print("Connexions reussies :", counts["SUCCESS"])
print("Connexions echouees :", counts["FAILED"])
print("Dataset genere :", OUTPUT.name)
print("=" * 50)
