
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "red_team"
RESULTS = ROOT / "results" / "red_team"

RESULTS.mkdir(parents=True, exist_ok=True)

# Chargement des donnees
df = pd.read_csv(DATA / "login_events.csv")

print("=" * 50)
print("ANALYSE DES TRACES D'AUTHENTIFICATION")
print("=" * 50)

print("Dimensions :", df.shape)
print("Valeurs manquantes :", df.isna().sum().sum())
print("Doublons :", df.duplicated().sum())

# Verification de la qualite
assert not df.isna().any().any()
assert not df.duplicated().any()
assert df["label"].isin([0, 1]).all()
assert df["status"].isin(["SUCCESS", "FAILED"]).all()
assert df.groupby("session_id")["label"].nunique().eq(1).all()

print("Validation des donnees : OK")

df["timestamp"] = pd.to_datetime(
    df["timestamp"], utc=True
)

# Construction des observations par session
sessions = df.groupby("session_id").agg(
    total_attempts=("status", "size"),
    failed_attempts=("status", lambda x: (x == "FAILED").sum()),
    successful_attempts=("status", lambda x: (x == "SUCCESS").sum()),
    start_time=("timestamp", "min"),
    end_time=("timestamp", "max"),
    label=("label", "first")
).reset_index()

sessions["failure_rate"] = (
    sessions["failed_attempts"] /
    sessions["total_attempts"]
)

sessions["duration_seconds"] = (
    sessions["end_time"] - sessions["start_time"]
).dt.total_seconds()

sessions = sessions.drop(
    columns=["start_time", "end_time"]
)

# Sauvegarde
sessions.to_csv(
    DATA / "login_sessions.csv",
    index=False
)

print("\nObservations par session :", len(sessions))

print("\nDistribution des classes :")
print(sessions["label"].value_counts())

print("\nApercu des donnees :")
print(sessions.head().to_string(index=False))

# Visualisation statistique
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = ["#008574", "#C62828"]

counts = sessions["label"].value_counts().reindex([0, 1])

bars = axes[0].bar(
    ["Normal", "Suspect"],
    counts.values,
    color=colors,
    width=0.55
)

axes[0].bar_label(bars, padding=3)
axes[0].set_title("Distribution des sessions")
axes[0].set_ylabel("Nombre de sessions")
axes[0].set_ylim(0, counts.max() * 1.15)

for label, name, color in [
    (0, "Normal", colors[0]),
    (1, "Suspect", colors[1])
]:
    values = sessions.loc[
        sessions["label"] == label,
        "failed_attempts"
    ]

    axes[1].hist(
        values,
        bins=np.arange(-0.5, 13.5, 1),
        weights=np.full(len(values), 100 / len(values)),
        alpha=0.65,
        color=color,
        label=name,
        edgecolor="white"
    )

axes[1].set_title("Tentatives echouees par session")
axes[1].set_xlabel("Nombre d'echecs")
axes[1].set_ylabel("Pourcentage des sessions")
axes[1].legend()

fig.tight_layout()

fig.savefig(
    RESULTS / "login_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nFichiers generes :")
print("data/red_team/login_sessions.csv")
print("results/red_team/login_analysis.png")
print("=" * 50)
