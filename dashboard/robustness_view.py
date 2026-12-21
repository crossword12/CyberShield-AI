import pandas as pd
import streamlit as st
import altair as alt


def render_defense_results(root):

    st.divider()

    st.subheader("Évaluation adversariale")

    dataset = st.radio(
        "Jeu d'évaluation",
        ["Validation", "Test final"],
        horizontal=True
    )

    st.caption(
        "Perturbations contrôlées sur sjit et djit, "
        "avec comparaison avant et après défense."
    )

    filename = (
        "robustness_defense_validation.csv"
        if dataset == "Validation"
        else "robustness_final_test_metrics.csv"
    )

    data = pd.read_csv(
        root / "results/metrics" / filename
    )

    original = data[
        (data["model"] == "RF SOC") &
        (data["intensity"] == 0)
    ].iloc[0]

    protected = data[
        (data["model"] == "RF Defended") &
        (data["intensity"] == 0)
    ].iloc[0]

    change = data.loc[
        data["model"] == "RF Defended",
        "prediction_change_rate"
    ].max()

    a, b, c = st.columns(3)

    a.metric("F1-score initial", f"{original['f1_score']:.2%}")
    b.metric("F1-score protégé", f"{protected['f1_score']:.2%}")
    c.metric("Variation maximale protégée", f"{change:.2%}")

    colors = alt.Scale(
        domain=["RF SOC", "RF Defended"],
        range=["#60A5FA", "#14B8A6"]
    )

    left, right = st.columns(2)

    with left:
        with st.container(border=True):

            st.subheader("Performance avant / après")

            chart = alt.Chart(data).mark_line(
                point=True
            ).encode(
                x=alt.X(
                    "intensity:O",
                    title="Intensité (%)"
                ),
                y=alt.Y(
                    "f1_score:Q",
                    title="F1-score",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%")
                ),
                color=alt.Color(
                    "model:N", scale=colors, title="Modèle"
                ),
                tooltip=["model", "intensity", "f1_score"]
            ).properties(height=220)

            st.altair_chart(chart)

    with right:
        with st.container(border=True):

            st.subheader("Stabilité des prédictions")

            chart = alt.Chart(data).mark_line(
                point=True
            ).encode(
                x=alt.X(
                    "intensity:O",
                    title="Intensité (%)"
                ),
                y=alt.Y(
                    "prediction_change_rate:Q",
                    title="Prédictions modifiées",
                    axis=alt.Axis(format=".2%")
                ),
                color=alt.Color(
                    "model:N", scale=colors, title="Modèle"
                ),
                tooltip=[
                    "model",
                    "intensity",
                    "prediction_change_rate"
                ]
            ).properties(height=220)

            st.altair_chart(chart)

    st.dataframe(data.round(4), hide_index=True)

    if dataset == "Validation":
        art_results = pd.read_csv(
            root / "results/metrics/art_robustness_validation.csv"
        )

        agreements = (
            art_results["art_sklearn_agreement"]
            .astype(str).str.lower().eq("true").sum()
        )

        if agreements == len(art_results):
            st.success(
                f"ART : {agreements}/{len(art_results)} "
                "évaluations concordantes avec scikit-learn."
            )
        else:
            st.warning(
                f"ART : {agreements}/{len(art_results)} "
                "évaluations concordantes."
            )

    else:
        total = int(data["evaluated"].min())
        rejected = int(data["rejected"].max())
        coverage = data["coverage"].min()

        st.success(
            f"Test final : {total:,} observations par scénario | "
            f"Couverture : {coverage:.0%} | "
            f"Rejets maximum : {rejected}"
        )

    st.caption(
        "La défense cible les perturbations de sjit et djit. "
        "Elle ne garantit pas une robustesse générale."
    )
