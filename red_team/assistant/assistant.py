
from pathlib import Path
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[2]

MODELS = ROOT / "red_team" / "assistant" / "models"
RESULTS = ROOT / "results" / "red_team"

FEATURE_NAMES = {
    "total_attempts": "Nombre de tentatives",
    "failed_attempts": "Tentatives echouees",
    "failure_rate": "Taux d'echec",
    "duration_seconds": "Duree de la session",
    "dns_queries": "Requetes DNS",
    "response_rate": "Taux de reponse DNS",
    "mean_packet_size": "Taille moyenne des paquets"
}


def assign_priority(prediction, score):

    if prediction == 1 and score >= 0.80:
        return (
            "Elevee",
            "Examiner rapidement la session"
        )

    if prediction == 1 or score >= 0.30:
        return (
            "Moyenne",
            "Approfondir l'analyse des observations"
        )

    return (
        "Faible",
        "Conserver la session pour le suivi"
    )


def explain_prediction(model, row, features):

    path = model.decision_path(row)

    conditions = []

    for node_id in path.indices:

        feature_id = model.tree_.feature[node_id]

        # Ignorer la feuille finale
        if feature_id < 0:
            continue

        feature = features[feature_id]

        threshold = model.tree_.threshold[node_id]
        value = float(row.iloc[0, feature_id])

        operator = "<=" if value <= threshold else ">"

        name = FEATURE_NAMES.get(feature, feature)

        conditions.append(
            f"{name} ({value:.3f}) "
            f"{operator} {threshold:.3f}"
        )

    return " ; ".join(conditions)


def run_assistant():

    recommendations = []

    for scenario in ["authentication", "dns"]:

        bundle = joblib.load(
            MODELS / f"{scenario}_model.joblib"
        )

        model = bundle["model"]
        features = bundle["features"]

        test = pd.read_csv(
            RESULTS / f"{scenario}_test.csv"
        )

        positive_index = list(
            model.classes_
        ).index(1)

        for index, observation in test.iterrows():

            row = test.loc[[index], features]

            prediction = int(model.predict(row)[0])

            score = float(
                model.predict_proba(row)[0, positive_index]
            )

            priority, recommendation = assign_priority(
                prediction, score
            )

            explanation = explain_prediction(
                model, row, features
            )

            recommendations.append({
                "scenario": scenario,
                "session_id": observation["session_id"],
                "prediction": (
                    "Suspect" if prediction == 1 else "Normal"
                ),
                "suspicion_score": round(score * 100, 2),
                "priority": priority,
                "recommendation": recommendation,
                "explanation": explanation
            })

    output = pd.DataFrame(recommendations)

    output.to_csv(
        RESULTS / "assistant_recommendations.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 60)
    print("ASSISTANT INTELLIGENT RED TEAM")
    print("=" * 60)

    print("Observations analysees :", len(output))

    print("\nDistribution des priorites :")

    print(
        output.groupby(
            ["scenario", "priority"]
        ).size()
    )

    print("\nExemples de recommandations :")

    print(
        output.sort_values(
            "suspicion_score", ascending=False
        ).head(5).to_string(index=False)
    )

    print("\nFichier genere : assistant_recommendations.csv")


if __name__ == "__main__":
    run_assistant()
