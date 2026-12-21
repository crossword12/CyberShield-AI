import json
import time
import numpy as np
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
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

model = LogisticRegression(
    max_iter=2000,
    solver="lbfgs",
    random_state=42
)

print("=== ENTRAINEMENT LOGISTIC REGRESSION ===")

start = time.perf_counter()
model.fit(X_train, y_train)
duration = time.perf_counter() - start

predictions = model.predict(X_val)

matrix = confusion_matrix(y_val, predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()

metrics = {
    "model": "Logistic Regression",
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

joblib.dump(model, "blue_team/models/logistic_regression.joblib")

with open("results/metrics/logistic_regression_validation.json", "w") as f:
    json.dump(metrics, f, indent=4)

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Normal", "Attaque"]
).plot(cmap="Blues")

plt.title("Logistic Regression - Validation")
plt.tight_layout()
plt.savefig(
    "results/figures/logistic_regression_confusion.png",
    dpi=300
)
plt.close()

print("\nModele, metriques et graphique sauvegardes.")
