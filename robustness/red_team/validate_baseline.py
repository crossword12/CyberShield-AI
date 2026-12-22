
from pathlib import Path
import json

import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

REFERENCE = ROOT / "robustness" / "blue_team_reference"
RESULTS = ROOT / "results" / "red_team"

RESULTS.mkdir(parents=True, exist_ok=True)

# Chargement des variables explicatives
features = json.loads(
    (REFERENCE / "feature_columns.json").read_text()
)

# Chargement du seuil SOC
reference_metrics = json.loads(
    (
        REFERENCE /
        "results/metrics/rf_threshold_validation.json"
    ).read_text()
)

threshold = reference_metrics["optimized"]["threshold"]

# Chargement de la validation uniquement
df = pd.read_csv(
    REFERENCE / "data/processed/validation.csv"
)

assert len(features) == 42
assert set(features) == set(df.columns) - {"label"}

X = df[features]
y = df["label"]

assert y.isin([0, 1]).all()

# Chargement du modele transmis par la Blue Team
pipeline = joblib.load(
    REFERENCE /
    "blue_team/models/random_forest_pipeline.joblib"
)

positive_index = list(pipeline.classes_).index(1)

# Predictions sans reentrainement
probabilities = pipeline.predict_proba(X)[
    :, positive_index
]

predictions = (probabilities >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y, predictions, labels=[0, 1]
).ravel()

metrics = {
    "threshold": float(threshold),
    "accuracy": float(accuracy_score(y, predictions)),
    "precision": float(precision_score(y, predictions)),
    "recall": float(recall_score(y, predictions)),
    "f1_score": float(f1_score(y, predictions)),
    "false_positives": int(fp),
    "false_negatives": int(fn)
}

print("=" * 55)
print("VALIDATION DU MODELE BLUE TEAM")
print("=" * 55)

print("Observations :", len(df))
print("Variables :", len(features))
print("Seuil SOC :", threshold)

print("\nPerformance initiale :")

for key, value in metrics.items():
    print(f"{key}: {value}")

expected = reference_metrics["optimized"]

consistent = all(
    np.isclose(metrics[key], expected[key])
    for key in metrics
)

print("\nConformite aux resultats Blue Team :",
      "OK" if consistent else "A VERIFIER")

output = RESULTS / "robustness_validation_baseline.json"

output.write_text(
    json.dumps(metrics, indent=4),
    encoding="utf-8"
)

print("Resultats sauvegardes :", output.name)
print("Jeu de test final non utilise.")
