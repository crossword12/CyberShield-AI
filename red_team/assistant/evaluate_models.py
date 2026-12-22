
from pathlib import Path

import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[2]

MODELS = ROOT / "red_team" / "assistant" / "models"
RESULTS = ROOT / "results" / "red_team"

rows = []

fig, axes = plt.subplots(2, 2, figsize=(10, 9))

scenarios = ["authentication", "dns"]

for i, scenario in enumerate(scenarios):

    bundle = joblib.load(
        MODELS / f"{scenario}_model.joblib"
    )

    model = bundle["model"]
    features = bundle["features"]

    test = pd.read_csv(
        RESULTS / f"{scenario}_test.csv"
    )

    X = test[features]
    y = test["label"]

    # Prediction par intelligence artificielle
    pred_ai = model.predict(X)

    # Prediction par regle classique
    if scenario == "authentication":
        pred_rule = (
            test["failed_attempts"] >= 4
        ).astype(int)
    else:
        pred_rule = (
            test["dns_queries"] >= 9
        ).astype(int)

    methods = [
        ("Decision Tree", pred_ai),
        ("Regle classique", pred_rule)
    ]

    for j, (method, predictions) in enumerate(methods):

        cm = confusion_matrix(
            y, predictions, labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        rows.append({
            "scenario": scenario,
            "method": method,
            "accuracy": accuracy_score(y, predictions),
            "precision": precision_score(
                y, predictions, zero_division=0
            ),
            "recall": recall_score(
                y, predictions, zero_division=0
            ),
            "f1": f1_score(
                y, predictions, zero_division=0
            ),
            "FP": fp,
            "FN": fn
        })

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Normal", "Suspect"]
        )

        display.plot(
            ax=axes[i, j],
            cmap="Blues",
            colorbar=False,
            values_format="d"
        )

        axes[i, j].set_title(
            f"{scenario.upper()} - {method}"
        )

        axes[i, j].set_xlabel("Prediction")
        axes[i, j].set_ylabel("Classe reelle")

metrics = pd.DataFrame(rows)

metrics.to_csv(
    RESULTS / "assistant_metrics.csv",
    index=False
)

fig.tight_layout()

fig.savefig(
    RESULTS / "assistant_confusion_matrices.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Comparaison graphique des scores F1
comparison = metrics.pivot(
    index="scenario",
    columns="method",
    values="f1"
)

ax = comparison.plot(
    kind="bar",
    figsize=(9, 5),
    color=["#008574", "#7E8795"],
    rot=0
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3)

ax.set_title("Comparaison IA et regles classiques")
ax.set_ylabel("F1-score")
ax.set_xlabel("Scenario")
ax.set_ylim(0, 1.15)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

plt.savefig(
    RESULTS / "assistant_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("=" * 70)
print("EVALUATION IA VS REGLES CLASSIQUES")
print("=" * 70)

print(metrics.round(4).to_string(index=False))

print("\nFichiers generes :")
print("assistant_metrics.csv")
print("assistant_confusion_matrices.png")
print("assistant_comparison.png")
