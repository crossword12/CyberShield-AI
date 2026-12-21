import json
import time
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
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

X_train, y_train = train["X"], train["y"]
X_val, y_val = val["X"], val["y"]

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=4
)

print("=== ENTRAINEMENT RANDOM FOREST ===")

start = time.perf_counter()
model.fit(X_train, y_train)
duration = time.perf_counter() - start

predictions = model.predict(X_val)

matrix = confusion_matrix(y_val, predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()

metrics = {
    "model": "Random Forest",
    "dataset": "validation",
    "accuracy": accuracy_score(y_val, predictions),
    "precision": precision_score(y_val, predictions),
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
    target_names=["Normal", "Attaque"]
))

joblib.dump(model, "blue_team/models/random_forest.joblib")

with open("results/metrics/random_forest_validation.json", "w") as f:
    json.dump(metrics, f, indent=4)

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Normal", "Attaque"]
).plot(cmap="Blues")

plt.title("Random Forest - Validation")
plt.tight_layout()
plt.savefig("results/figures/random_forest_confusion.png", dpi=300)
plt.close()

print("\nModele, metriques et graphique sauvegardes.")
