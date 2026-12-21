import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from soar.playbooks import authentication_playbook

data = pd.read_csv("data/red_team/login_sessions.csv")

events = [
    authentication_playbook(int(attempts))
    for attempts in data["failed_attempts"]
]

data["priority"] = [e["priority"] for e in events]

data["prediction"] = (
    data["priority"] != "LOW"
).astype(int)

y_true = data["label"]
y_pred = data["prediction"]

tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

results = {
    "detector": "Authentication SOAR",
    "dataset": "Red Team",
    "samples": len(data),
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "precision": float(precision_score(
        y_true, y_pred, zero_division=0
    )),
    "recall": float(recall_score(
        y_true, y_pred, zero_division=0
    )),
    "f1_score": float(f1_score(
        y_true, y_pred, zero_division=0
    )),
    "true_positives": int(tp),
    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn)
}

print("=== EVALUATION AUTHENTIFICATION RED TEAM ===")

for key, value in results.items():
    print(f"{key}: {value}")

print("\n=== DISTRIBUTION DES PRIORITES ===")
print(data["priority"].value_counts())

Path("results/metrics").mkdir(parents=True, exist_ok=True)

with open(
    "results/metrics/red_team_authentication.json", "w"
) as f:
    json.dump(results, f, indent=4)

print("\nEvaluation sauvegardee.")
