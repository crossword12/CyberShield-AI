import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

original_model = joblib.load(
    "blue_team/models/random_forest_pipeline.joblib"
)

required = list(original_model.feature_names_in_)

with open("results/metrics/rf_threshold_validation.json") as f:
    threshold = json.load(f)["optimized"]["threshold"]

excluded = {"sjit", "djit"}

protected_model = clone(original_model)

preprocessor = protected_model.named_steps["preprocessor"]

transformers = []

for name, transformer, columns in preprocessor.transformers:
    selected = [c for c in columns if c not in excluded]
    transformers.append((name, transformer, selected))

preprocessor.set_params(
    transformers=transformers,
    remainder="drop"
)

train = pd.read_csv("data/processed/train.csv")

X_train = train[required].replace(
    [np.inf, -np.inf], np.nan
)

y_train = train["label"]

print("=== ENTRAINEMENT DU MODELE PROTEGE ===")
print("Variables ignorees :", sorted(excluded))
print("Seuil SOC :", threshold)

protected_model.fit(X_train, y_train)

joblib.dump(
    protected_model,
    "blue_team/models/random_forest_defended_pipeline.joblib"
)

results = []

for name, model in [
    ("RF SOC", original_model),
    ("RF Defended", protected_model)
]:

    reference_predictions = None

    for intensity in [0, 5, 10, 20]:

        if intensity == 0:
            data = pd.read_csv("data/processed/validation.csv")
        else:
            data = pd.read_csv(
                f"data/red_team/robustness/validation_{intensity:02d}.csv"
            )

        X = data[required]
        y = data["label"]

        scores = model.predict_proba(X)[:, 1]
        predictions = (scores >= threshold).astype(int)

        if intensity == 0:
            reference_predictions = predictions.copy()

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        results.append({
            "model": name,
            "intensity": intensity,
            "accuracy": accuracy_score(y, predictions),
            "precision": precision_score(
                y, predictions, zero_division=0
            ),
            "recall": recall_score(y, predictions),
            "f1_score": f1_score(y, predictions),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "prediction_change_rate": float(
                np.mean(predictions != reference_predictions)
            )
        })

comparison = pd.DataFrame(results)

print("\n=== COMPARAISON AVANT / APRES DEFENSE ===")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "results/metrics/robustness_defense_validation.csv",
    index=False
)

with open("results/metrics/defense_config.json", "w") as f:
    json.dump({
        "method": "Feature ablation",
        "excluded_features": sorted(excluded),
        "threshold": threshold,
        "dataset": "validation"
    }, f, indent=4)

print("\nModele protege et resultats sauvegardes.")
