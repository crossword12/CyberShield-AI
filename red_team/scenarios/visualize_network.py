
from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "red_team"
RESULTS = ROOT / "results" / "red_team"

RESULTS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA / "network_sessions.csv")

normal = df[df["label"] == 0]
suspect = df[df["label"] == 1]

colors = ["#008574", "#C62828"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Graphique 1 : taux de reponse DNS
box = axes[0].boxplot(
    [
        normal["response_rate"] * 100,
        suspect["response_rate"] * 100
    ],
    patch_artist=True
)

for patch, color in zip(box["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

axes[0].set_xticks([1, 2], ["Normal", "Suspect"])
axes[0].set_title("Taux de reponse DNS par classe")
axes[0].set_ylabel("Taux de reponse (%)")
axes[0].grid(axis="y", alpha=0.2)

# Graphique 2 : relation entre requetes et reponses
for subset, name, color in [
    (normal, "Normal", colors[0]),
    (suspect, "Suspect", colors[1])
]:
    axes[1].scatter(
        subset["dns_queries"],
        subset["response_rate"] * 100,
        color=color,
        alpha=0.7,
        label=name,
        edgecolors="white",
        s=65
    )

axes[1].set_title("Analyse multicritere du trafic DNS")
axes[1].set_xlabel("Nombre de requetes DNS")
axes[1].set_ylabel("Taux de reponse (%)")
axes[1].legend()
axes[1].grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    RESULTS / "network_analysis.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Statistiques
summary = df.groupby("label").agg(
    sessions=("session_id", "count"),
    requetes_moyennes=("dns_queries", "mean"),
    taux_reponse_moyen=("response_rate", "mean")
)

summary["taux_reponse_moyen"] *= 100

summary.index = ["Normal", "Suspect"]

print("=" * 50)
print("STATISTIQUES DU TRAFIC DNS")
print("=" * 50)

print("Total des paquets :", df["total_packets"].sum())
print("Requetes DNS :", df["dns_queries"].sum())
print("Reponses DNS :", df["dns_responses"].sum())
print("Sans reponse :", df["unanswered_queries"].sum())

print("\n", summary.round(2).to_string())

print("\nGraphique genere : network_analysis.png")
