import json
import joblib
import pandas as pd
import numpy as np

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

model = joblib.load(
    "blue_team/models/random_forest_pipeline.joblib"
)

val = pd.read_csv("data/processed/validation.csv")

X = val.drop(columns=["label"]).replace([np.inf, -np.inf], np.nan)
y = val["label"]

scores = model.predict_proba(X)[:, 1]

precision, recall, thresholds = precision_recall_curve(y, scores)

valid = thresholds[recall[:-1] >= 0.97]
best_threshold = float(valid.max())

def evaluate(threshold):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1_score": f1_score(y, pred),
        "false_positives": int(fp),
        "false_negatives": int(fn)
    }

results = {
    "default": evaluate(0.5),
    "optimized": evaluate(best_threshold)
}

for name, metrics in results.items():
    print(f"\n=== {name.upper()} ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")

with open("results/metrics/rf_threshold_validation.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nOptimisation du seuil terminee.")
