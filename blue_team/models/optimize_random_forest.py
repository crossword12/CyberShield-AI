import json
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

train = np.load("data/processed/train.npz")
val = np.load("data/processed/validation.npz")

X_train, y_train = train["X"], train["y"]
X_val, y_val = val["X"], val["y"]

parameters = {
    "n_estimators": [100, 150, 200],
    "max_depth": [12, 20, 30, None],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", "log2"],
    "class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

search = RandomizedSearchCV(
    estimator=RandomForestClassifier(
        random_state=42,
        n_jobs=2
    ),
    param_distributions=parameters,
    n_iter=10,
    cv=cv,
    scoring="f1",
    random_state=42,
    n_jobs=2,
    verbose=2
)

print("=== OPTIMISATION RANDOM FOREST ===")

start = time.perf_counter()
search.fit(X_train, y_train)
duration = time.perf_counter() - start

model = search.best_estimator_
predictions = model.predict(X_val)

tn, fp, fn, tp = confusion_matrix(
    y_val, predictions, labels=[0, 1]
).ravel()

metrics = {
    "model": "Random Forest Optimized",
    "dataset": "validation",
    "accuracy": accuracy_score(y_val, predictions),
    "precision": precision_score(y_val, predictions),
    "recall": recall_score(y_val, predictions),
    "f1_score": f1_score(y_val, predictions),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "best_cv_f1": search.best_score_,
    "optimization_time": duration,
    "best_parameters": search.best_params_
}

print("\n=== MEILLEURS PARAMETRES ===")
print(search.best_params_)

print("\n=== RESULTATS VALIDATION ===")

for key, value in metrics.items():
    print(f"{key}: {value}")

joblib.dump(
    model,
    "blue_team/models/random_forest_optimized.joblib"
)

with open("results/metrics/random_forest_optimized.json", "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame(search.cv_results_).to_csv(
    "results/metrics/random_forest_search.csv",
    index=False
)

print("\nOptimisation terminee.")
