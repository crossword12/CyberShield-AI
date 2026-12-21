import json
import joblib
import numpy as np
import pandas as pd
import art

from scipy.sparse import issparse

from art.estimators.classification.scikitlearn import (
    ScikitlearnRandomForestClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

with open("results/metrics/defense_config.json") as f:
    threshold = json.load(f)["threshold"]

models = {
    "RF SOC": "blue_team/models/random_forest_pipeline.joblib",
    "RF Defended":
        "blue_team/models/random_forest_defended_pipeline.joblib"
}

results = []

print("=== EVALUATION ART ===")
print("Version ART :", art.__version__)
print("Seuil SOC :", threshold)

for name, path in models.items():

    pipeline = joblib.load(path)

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    art_classifier = ScikitlearnRandomForestClassifier(
        model=classifier
    )

    required = list(pipeline.feature_names_in_)
    reference_predictions = None

    for intensity in [0, 5, 10, 20]:

        if intensity == 0:
            data = pd.read_csv(
                "data/processed/validation.csv"
            )
        else:
            data = pd.read_csv(
                f"data/red_team/robustness/validation_{intensity:02d}.csv"
            )

        X = data[required]
        y = data["label"]

        transformed = preprocessor.transform(X)

        if issparse(transformed):
            transformed = transformed.toarray()

        probabilities = art_classifier.predict(
            transformed
        )

        sklearn_probabilities = pipeline.predict_proba(X)

        np.testing.assert_allclose(
            probabilities,
            sklearn_probabilities,
            rtol=1e-6,
            atol=1e-8
        )

        predictions = (
            probabilities[:, 1] >= threshold
        ).astype(int)

        sklearn_predictions = (
            sklearn_probabilities[:, 1] >= threshold
        ).astype(int)

        assert np.array_equal(
            predictions, sklearn_predictions
        )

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
                np.mean(
                    predictions != reference_predictions
                )
            ),
            "art_sklearn_agreement": True
        })

        print(
            name,
            "| Intensite :", intensity,
            "| Concordance ART/sklearn : OK"
        )

comparison = pd.DataFrame(results)

print("\n=== RESULTATS ART ===")
print(comparison.round(4).to_string(index=False))

comparison.to_csv(
    "results/metrics/art_robustness_validation.csv",
    index=False
)

print("\nEvaluation ART terminee.")
