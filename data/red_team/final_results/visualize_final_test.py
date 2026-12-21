from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/red_team"

df = pd.read_csv(
    RESULTS / "robustness_final_test_metrics.csv"
)

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

colors = {
    "RF SOC": "#7C8798",
    "RF Defended": "#00897B"
}

names = {
    "RF SOC": "RF initial",
    "RF Defended": "RF protege"
}

metrics = [
    ("f1_score", "Evolution du F1-score (%)", 100),
    ("prediction_change_rate",
     "Changement des predictions (%)", 100),
    ("false_positives", "Nombre de faux positifs", 1),
    ("false_negatives", "Nombre de faux negatifs", 1)
]

for ax, (metric, title, factor) in zip(
    axes.flat, metrics
):

    for model in df["model"].unique():

        subset = df[
            df["model"] == model
        ].sort_values("intensity")

        ax.plot(
            subset["intensity"],
            subset[metric] * factor,
            marker="o",
            linewidth=2,
            color=colors[model],
            label=names[model]
        )

    ax.set_title(title)
    ax.set_xlabel("Intensite de perturbation (%)")
    ax.set_xticks([0, 5, 10, 20])
    ax.grid(alpha=0.2)
    ax.legend()

fig.suptitle(
    "Evaluation finale de robustesse - Avant et apres defense",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

plt.savefig(
    RESULTS / "robustness_final_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Graphique genere : robustness_final_comparison.png")