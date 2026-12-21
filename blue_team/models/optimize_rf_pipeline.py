import json
import time
import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/validation.csv")

X_train = train.drop(columns=["label"]).replace([np.inf, -np.inf], np.nan)
y_train = train["label"]

X_val = val.drop(columns=["label"]).replace([np.inf, -np.inf], np.nan)
y_val = val["label"]

preprocessor = clone(joblib.load(
    "blue_team/models/preprocessor.joblib"
))

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=2
    ))
])

parameters = {
    "classifier__n_estimators": [100, 150, 200],
    "classifier__max_depth": [12, 20, 30, None],
    "classifier__min_samples_leaf": [1, 2, 4, 8],
    "classifier__max_features": ["sqrt", "log2"],
    "classifier__class_weight": [None, "balanced"]
}

search = RandomizedSearchCV(
    pipeline,
    param_distributions=parameters,
    n_iter=10,
    cv=StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    ),
    scoring="f1",
    random_state=42,
    n_jobs=2,
    verbose=2
)

print("=== VALIDATION CROISEE AVEC PIPELINE ===")

start = time.perf_counter()
search.fit(X_train, y_train)
duration = time.perf_counter() - start

predictions = search.best_estimator_.predict(X_val)

tn, fp, fn, tp = confusion_matrix(
    y_val, predictions, labels=[0, 1]
).ravel()

metrics = {
    "model": "Random Forest Pipeline",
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

print("\n=== RESULTATS ===")
for key, value in metrics.items():
    print(f"{key}: {value}")

joblib.dump(
    search.best_estimator_,
    "blue_team/models/random_forest_pipeline.joblib"
)

with open("results/metrics/random_forest_pipeline.json", "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame(search.cv_results_).to_csv(
    "results/metrics/random_forest_pipeline_search.csv",
    index=False
)

print("\nPipeline optimise et sauvegarde.")
