import json
import time
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

train = np.load("data/processed/train.npz")
val = np.load("data/processed/validation.npz")

X_train = train["X"]
X_val, y_val = val["X"], val["y"]

model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42,
    n_jobs=4
)

print("=== ENTRAINEMENT ISOLATION FOREST ===")

start = time.perf_counter()
model.fit(X_train)
duration = time.perf_counter() - start

# -1 = anomalie ; 1 = observation normale
predictions = (model.predict(X_val) == -1).astype(int)

matrix = confusion_matrix(y_val, predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()

metrics = {
    "model": "Isolation Forest",
    "dataset": "validation",
    "accuracy": accuracy_score(y_val, predictions),
    "precision": precision_score(y_val, predictions, zero_division=0),
    "recall": recall_score(y_val, predictions),
    "f1_score": f1_score(y_val, predictions),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "training_time": duration
}

print("\n=== RESULTATS ===")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\n=== RAPPORT DE CLASSIFICATION ===")
print(classification_report(
    y_val, predictions,
    target_names=["Normal", "Attaque"],
    zero_division=0
))

scores = -model.decision_function(X_val)

print("\n=== 5 OBSERVATIONS LES PLUS ATYPIQUES ===")
for i in np.argsort(scores)[-5:][::-1]:
    print(f"Index : {i}, score : {scores[i]:.6f}, "
          f"classe reelle : {y_val[i]}")

joblib.dump(model, "blue_team/models/isolation_forest.joblib")

with open("results/metrics/isolation_forest_validation.json", "w") as f:
    json.dump(metrics, f, indent=4)

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Normal", "Attaque"]
).plot(cmap="Blues")

plt.title("Isolation Forest - Validation")
plt.tight_layout()
plt.savefig("results/figures/isolation_forest_confusion.png", dpi=300)
plt.close()

print("\nModele, metriques et graphique sauvegardes.")
