from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from generate_perturbations import perturb_measurements

ROOT = Path(__file__).resolve().parents[2]

REFERENCE = ROOT / "robustness/blue_team_reference"
DEFENSE = ROOT / "robustness/blue_team_defense"
OUTPUT = ROOT / "results/red_team"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Importation du validateur Blue Team
sys.path.insert(0, str(DEFENSE / "robustness"))

from input_validator import validate_inputs

# Configuration de la defense
with open(
    DEFENSE / "results/metrics/defense_config.json"
) as f:
    config = json.load(f)

THRESHOLD = config["threshold"]

assert THRESHOLD == 0.45142657180120743

# Chargement des modeles deja entraines
models = {
    "RF SOC": joblib.load(
        REFERENCE /
        "blue_team/models/random_forest_pipeline.joblib"
    ),
    "RF Defended": joblib.load(
        DEFENSE /
        "blue_team/models/random_forest_defended_pipeline.joblib"
    )
}

required = list(models["RF SOC"].feature_names_in_)

assert len(required) == 42

assert required == list(
    models["RF Defended"].feature_names_in_
)

# Chargement du jeu de test final
original = pd.read_csv(
    REFERENCE / "data/processed/test_clean.csv"
)

assert set(original["label"].unique()) == {0, 1}

print("=" * 65)
print("EVALUATION FINALE - AVANT ET APRES DEFENSE")
print("=" * 65)

print("Observations :", len(original))
print("Variables :", len(required))
print("Seuil SOC :", THRESHOLD)
print("Variables perturbees : sjit, djit")
print()

results = []
reference_predictions = {}
reference_mask = None

for intensity in [0, 5, 10, 20]:

    if intensity == 0:
        data = original.copy()
        changed_rows = 0
    else:
        data, changed_rows = perturb_measurements(
            original, intensity / 100
        )

    # Validation des entrees
    guard = validate_inputs(data, required)

    valid = guard["valid"].to_numpy(dtype=bool)

    rejected = int((~valid).sum())

    if reference_mask is None:
        reference_mask = valid.copy()
    else:
        assert np.array_equal(valid, reference_mask), (
            "Population valide differente entre variantes"
        )

    assert valid.any()

    X = data.loc[valid, required]
    y = data.loc[valid, "label"]

    print(f"Intensite : +/- {intensity}%")
    print("Observations modifiees :", changed_rows)
    print("Observations valides :", len(X))
    print("Observations rejetees :", rejected)

    for name, model in models.items():

        positive_index = list(model.classes_).index(1)

        scores = model.predict_proba(X)[:, positive_index]

        predictions = (scores >= THRESHOLD).astype(int)

        if intensity == 0:
            reference_predictions[name] = predictions.copy()

        tn, fp, fn, tp = confusion_matrix(
            y, predictions, labels=[0, 1]
        ).ravel()

        change_rate = np.mean(
            predictions != reference_predictions[name]
        )

        results.append({
            "model": name,
            "intensity": intensity,
            "observations": len(data),
            "evaluated": len(X),
            "rejected": rejected,
            "coverage": len(X) / len(data),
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
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "fnr": fn / (fn + tp) if fn + tp else 0,
            "prediction_change_rate": float(change_rate)
        })

    print()

comparison = pd.DataFrame(results)

comparison.to_csv(
    OUTPUT / "robustness_final_test_metrics.csv",
    index=False
)

columns = [
    "model",
    "intensity",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "false_positives",
    "false_negatives",
    "prediction_change_rate"
]

print("=" * 65)
print("RESULTATS COMPARATIFS FINAUX")
print("=" * 65)

print(comparison[columns].round(4).to_string(index=False))

print()
print("Fichier genere : robustness_final_test_metrics.csv")
print("Aucun reentrainement ni changement du seuil.")
print("=" * 65)