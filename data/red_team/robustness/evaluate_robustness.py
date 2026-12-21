
from pathlib import Path
import json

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
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

REFERENCE = ROOT / "robustness" / "blue_team_reference"

VARIANTS = (
    ROOT / "robustness" /
    "red_team" / "validation_variants"
)

RESULTS = ROOT / "results" / "red_team"

features = json.loads(
    (REFERENCE / "feature_columns.json").read_text()
)

reference_metrics = json.loads(
    (
        REFERENCE /
        "results/metrics/rf_threshold_validation.json"
    ).read_text()
)

threshold = reference_metrics["optimized"]["threshold"]

pipeline = joblib.load(
    REFERENCE /
    "blue_team/models/random_forest_pipeline.joblib"
)

positive_index = list(pipeline.classes_).index(1)

original = pd.read_csv(
    REFERENCE / "data/processed/validation.csv"
)

datasets = {
    0: original,
    5: pd.read_csv(VARIANTS / "validation_05.csv"),
    10: pd.read_csv(VARIANTS / "validation_10.csv"),
    20: pd.read_csv(VARIANTS / "validation_20.csv")
}

rows = []

for intensity, df in datasets.items():

    pd.testing.assert_series_equal(
        df["label"], original["label"]
    )

    X = df[features]
    y = df["label"]

    probabilities = pipeline.predict_proba(X)[
        :, positive_index
    ]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    rows.append({
        "intensity": intensity,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y, predictions, zero_division=0
        ),
        "false_positives": fp,
        "false_negatives": fn,
        "fnr": fn / (fn + tp)
    })

metrics = pd.DataFrame(rows)

metrics.to_csv(
    RESULTS / "robustness_validation_metrics.csv",
    index=False
)

# Visualisation des performances
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(
    metrics["intensity"],
    metrics["recall"] * 100,
    marker="o",
    color="#008574",
    label="Rappel"
)

axes[0].plot(
    metrics["intensity"],
    metrics["f1_score"] * 100,
    marker="s",
    color="#2563EB",
    label="F1-score"
)

axes[0].set_title("Robustesse du Random Forest")
axes[0].set_xlabel("Intensite de perturbation (%)")
axes[0].set_ylabel("Performance (%)")
axes[0].set_xticks([0, 5, 10, 20])
axes[0].legend()
axes[0].grid(alpha=0.2)

bars = axes[1].bar(
    metrics["intensity"].astype(str) + "%",
    metrics["false_negatives"],
    color=["#008574", "#E9A23B", "#E67E22", "#C62828"]
)

axes[1].bar_label(bars, padding=3)
axes[1].set_title("Evolution des faux negatifs")
axes[1].set_xlabel("Intensite de perturbation")
axes[1].set_ylabel("Nombre de faux negatifs")
axes[1].set_ylim(
    0, metrics["false_negatives"].max() * 1.2
)
axes[1].grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    RESULTS / "robustness_validation_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("=" * 80)
print("EVALUATION DE ROBUSTESSE - VALIDATION")
print("=" * 80)

print(metrics.round(4).to_string(index=False))

print("\nFichiers generes :")
print("robustness_validation_metrics.csv")
print("robustness_validation_curve.png")

print("\nModele et seuil inchanges.")
print("Jeu de test final non utilise.")
