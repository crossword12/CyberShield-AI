
from pathlib import Path

import pandas as pd
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "red_team"
MODELS = ROOT / "red_team" / "assistant" / "models"
RESULTS = ROOT / "results" / "red_team"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

scenarios = {
    "authentication": {
        "file": "login_sessions.csv",
        "features": [
            "total_attempts",
            "failed_attempts",
            "failure_rate",
            "duration_seconds"
        ]
    },
    "dns": {
        "file": "network_sessions.csv",
        "features": [
            "dns_queries",
            "response_rate",
            "duration_seconds",
            "mean_packet_size"
        ]
    }
}

for name, config in scenarios.items():

    print("\n" + "=" * 50)
    print("MODELE :", name.upper())
    print("=" * 50)

    df = pd.read_csv(DATA / config["file"])
    features = config["features"]

    # Separation stratifiee
    train, test = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=df["label"]
    )

    X_train = train[features]
    y_train = train["label"]

    # Arbre de decision
    model = DecisionTreeClassifier(
        max_depth=3,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42
    )

    # Validation croisee sur l'entrainement uniquement
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    # Entrainement final
    model.fit(X_train, y_train)

    # Sauvegarde du modele
    model_path = MODELS / f"{name}_model.joblib"

    joblib.dump(
        {
            "model": model,
            "features": features
        },
        model_path
    )

    # Conservation du jeu de test
    test[
        ["session_id"] + features + ["label"]
    ].to_csv(
        RESULTS / f"{name}_test.csv",
        index=False
    )

    print("Nombre d'observations :", len(df))
    print("Entrainement :", len(train))
    print("Test :", len(test))
    print("Variables :", features)
    print("F1 moyen CV :", round(scores.mean(), 4))
    print("Ecart-type CV :", round(scores.std(), 4))

    print("\nDistribution entrainement :")
    print(y_train.value_counts())

    print("\nModele sauvegarde :", model_path.name)

print("\nENTRAINEMENT TERMINE AVEC SUCCES")
