import json
import sqlite3
import joblib
import pandas as pd
import streamlit as st
import altair as alt

from robustness.input_validator import validate_inputs
from soar.audit import DB_PATH, initialize_db
from dashboard.robustness_view import render_defense_results


def render_experiments(root):

    st.title("Robustesse et apprentissage automatique")

    robustness_tab, rl_tab = st.tabs([
        "Adversarial AI", "Q-learning"
    ])

    with robustness_tab:

        st.subheader("Validation des données d'entrée")
        st.caption("Contrôle de conformité avant la prédiction IA")

        if st.button("Tester le mécanisme de défense"):

            model = joblib.load(
                root / "blue_team/models/random_forest_pipeline.joblib"
            )

            required = list(model.feature_names_in_)

            data = pd.read_csv(
                root / "data/processed/validation.csv"
            )

            result = validate_inputs(data, required)

            a, b = st.columns(2)

            a.metric("Observations conformes", int(result["valid"].sum()))
            b.metric("Observations signalées", int((~result["valid"]).sum()))

            samples = data.head(3).copy().reset_index(drop=True)

            samples.loc[0, "dur"] = -1
            samples.loc[1, "sttl"] = 300
            samples.loc[2, "sbytes"] = -50

            st.subheader("Tests sur des entrées invalides")
            st.dataframe(
                validate_inputs(samples, required),
                hide_index=True
            )

        render_defense_results(root)

    with rl_tab:

        st.subheader("Politique de réponse apprise")

        with open(root / "results/metrics/q_learning.json") as f:
            results = json.load(f)

        a, b, c = st.columns(3)

        a.metric("Épisodes", results["training_episodes"])
        b.metric("Politique fixe", results["baseline_mean_reward"])
        c.metric("Q-learning", results["q_learning_mean_reward"])

        comparison = pd.DataFrame({
            "Politique": ["Fixe", "Q-learning"],
            "Récompense moyenne": [
                results["baseline_mean_reward"],
                results["q_learning_mean_reward"]
            ]
        })

        chart_col, gain_col = st.columns([2, 1])

        with chart_col:
            chart = (
                alt.Chart(comparison)
                .mark_bar(size=30, cornerRadiusEnd=5)
                .encode(
                    x=alt.X(
                        "Récompense moyenne:Q",
                        title="Récompense moyenne"
                    ),
                    y=alt.Y(
                        "Politique:N",
                        title=None,
                        sort=["Fixe", "Q-learning"]
                    ),
                    color=alt.Color(
                        "Politique:N",
                        scale=alt.Scale(
                            domain=["Fixe", "Q-learning"],
                            range=["#64748B", "#14B8A6"]
                        ),
                        legend=None
                    ),
                    tooltip=[
                        "Politique",
                        "Récompense moyenne"
                    ]
                )
                .properties(height=150)
            )

            st.altair_chart(chart)

        with gain_col:
            baseline = results["baseline_mean_reward"]
            learned = results["q_learning_mean_reward"]

            if baseline > 0:
                gain = (learned - baseline) / baseline * 100

                st.metric(
                    "Gain de récompense moyen",
                    f"{gain:+.2f}%"
                )

        st.dataframe(
            pd.read_csv(root / "results/metrics/q_learning_policy.csv"),
            hide_index=True
        )

        st.caption("Expérience réalisée dans un environnement simulé.")


def render_audit():

    st.title("Journal d'audit")
    st.caption("Historique des événements et des décisions humaines")

    initialize_db()

    with sqlite3.connect(DB_PATH) as conn:
        history = pd.read_sql_query(
            "SELECT * FROM audit_history ORDER BY id DESC",
            conn
        )

    st.metric("Opérations enregistrées", len(history))

    st.dataframe(history, hide_index=True)

    st.download_button(
        "Exporter le journal CSV",
        history.to_csv(index=False).encode("utf-8"),
        file_name="audit_history.csv",
        mime="text/csv"
    )
