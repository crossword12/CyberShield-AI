import streamlit as st
import pandas as pd
import altair as alt


def render_overview(metrics, events):

    st.title("Centre de supervision")
    st.caption("Surveillance des événements et des alertes de sécurité")

    total = len(events)

    pending = 0 if events.empty else int(
        (events["human_decision"] == "PENDING").sum()
    )

    high = 0 if events.empty else int(
        (events["priority"] == "HIGH").sum()
    )

    rf = metrics[metrics["model"] == "RF SOC"].iloc[0]

    cards = [
        ("Événements enregistrés", total, "cyan"),
        ("Priorité élevée", high, "red"),
        ("En attente de validation", pending, "amber"),
        ("Rappel — test final", f"{rf['recall']:.2%}", "green")
    ]

    for column, (title, value, color) in zip(st.columns(4), cards):
        with column:
            st.markdown(
                f"""
                <div class="soc-kpi {color}">
                    <div class="kpi-label">{title}</div>
                    <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.write("")

    left, right = st.columns([1.6, 1])

    with left:
        with st.container(border=True):

            st.subheader("Performance des modèles")

            data = metrics.rename(columns={
                "f1_score": "F1-score",
                "recall": "Rappel"
            }).melt(
                id_vars="model",
                value_vars=["F1-score", "Rappel"],
                var_name="Métrique",
                value_name="Score"
            )

            chart = alt.Chart(data).mark_bar(
                cornerRadiusEnd=4
            ).encode(
                y=alt.Y("model:N", title=None, sort="-x"),
                yOffset="Métrique:N",
                x=alt.X(
                    "Score:Q",
                    title=None,
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format=".0%")
                ),
                color=alt.Color(
                    "Métrique:N",
                    scale=alt.Scale(range=["#14B8A6", "#60A5FA"]),
                    legend=alt.Legend(orient="top", title=None)
                ),
                tooltip=["model", "Métrique", "Score"]
            ).properties(height=270)

            st.altair_chart(chart)

    with right:
        with st.container(border=True):

            st.subheader("Gravité des événements")

            counts = pd.DataFrame({
                "Priorité": ["Élevée", "Moyenne", "Faible"],
                "Nombre": [
                    high,
                    0 if events.empty else int(
                        (events["priority"] == "MEDIUM").sum()
                    ),
                    0 if events.empty else int(
                        (events["priority"] == "LOW").sum()
                    )
                ]
            })

            if total > 0:

                chart = alt.Chart(counts).mark_arc(
                    innerRadius=60,
                    outerRadius=100,
                    cornerRadius=4
                ).encode(
                    theta="Nombre:Q",
                    color=alt.Color(
                        "Priorité:N",
                        scale=alt.Scale(
                            domain=["Élevée", "Moyenne", "Faible"],
                            range=["#FB7185", "#FBBF24", "#34D399"]
                        ),
                        legend=alt.Legend(orient="bottom")
                    ),
                    tooltip=["Priorité", "Nombre"]
                ).properties(height=235)

                st.altair_chart(chart)

                st.caption(
                    f"Élevée : {counts.iloc[0]['Nombre']}  |  "
                    f"Moyenne : {counts.iloc[1]['Nombre']}  |  "
                    f"Faible : {counts.iloc[2]['Nombre']}"
                )

            else:
                st.info("Aucun événement enregistré.")

    st.subheader("Derniers événements")

    if events.empty:
        st.info("Aucun événement enregistré.")
        return

    display = events.head(10)[[
        "timestamp",
        "event_type",
        "priority",
        "detector",
        "human_decision"
    ]].copy()

    display["timestamp"] = pd.to_datetime(
        display["timestamp"], utc=True
    ).dt.strftime("%d/%m/%Y %H:%M UTC")

    display["priority"] = display["priority"].replace({
        "HIGH": "Élevée",
        "MEDIUM": "Moyenne",
        "LOW": "Faible"
    })

    display["event_type"] = display["event_type"].replace({
        "NETWORK": "Réseau",
        "AUTHENTICATION": "Authentification",
        "INPUT_VALIDATION": "Validation des entrées"
    })

    display["human_decision"] = display["human_decision"].replace({
        "PENDING": "En attente",
        "APPROVED": "Approuvée",
        "REJECTED": "Refusée",
        "NOT_REQUIRED": "Journalisé"
    })

    display = display.rename(columns={
        "timestamp": "Horodatage",
        "event_type": "Événement",
        "priority": "Priorité",
        "detector": "Détecteur",
        "human_decision": "Statut"
    })

    colors = {
        "Élevée": "#FB7185",
        "Moyenne": "#FBBF24",
        "Faible": "#34D399"
    }

    styled = display.style.map(
        lambda value: f"color: {colors.get(value, '#E2E8F0')}; font-weight: bold",
        subset=["Priorité"]
    )

    st.dataframe(styled, hide_index=True)
