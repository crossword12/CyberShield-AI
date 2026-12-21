import json
import pandas as pd
import streamlit as st

from soar.detector import detect_network
from soar.playbooks import authentication_playbook
from soar.audit import save_event, review_event
from dashboard.red_team_view import render_red_team


def render_detection(root):

    st.title("Détection intelligente")
    st.caption("Analyse des observations dans le laboratoire autorisé")

    network_tab, auth_tab, red_tab = st.tabs([
    "Trafic réseau",
    "Authentification",
    "Traces Red Team"
    ])

    with network_tab:

        source = st.radio(
            "Source des données",
            ["Rejouer le dataset", "Importer un fichier CSV"]
        )

        data = None

        if source == "Rejouer le dataset":
            count = st.slider("Nombre d'observations", 5, 100, 10)

            data = pd.read_csv(
                root / "data/processed/validation.csv"
            ).sample(count, random_state=42)

        else:
            uploaded = st.file_uploader(
                "Importer des données réseau compatibles",
                type=["csv"]
            )

            if uploaded:
                try:
                    data = pd.read_csv(uploaded, nrows=501)

                    if len(data) > 500:
                        st.error("Maximum : 500 observations par import.")
                        data = None

                except Exception as error:
                    st.error(str(error))

        if data is not None:
            st.dataframe(data.head(5), hide_index=True)

        if st.button("Lancer la détection", disabled=data is None):

            try:
                with st.spinner("Analyse en cours..."):
                    events = detect_network(data, source)

                rows = [{
                    "Observation": e["evidence"]["observation"],
                    "Détecteur": e["detector"],
                    "Score": e["evidence"].get("score"),
                    "Priorité": e["priority"],
                    "Action recommandée": e["proposed_action"]
                } for e in events]

                st.success(f"{len(events)} événements analysés et enregistrés.")
                st.dataframe(pd.DataFrame(rows), hide_index=True)

            except Exception as error:
                st.error(str(error))

    with auth_tab:

        st.info("Simulation d'événements d'authentification.")

        attempts = st.number_input(
            "Nombre de connexions échouées",
            min_value=0,
            max_value=100,
            value=7
        )

        if st.button("Analyser les connexions"):
            event = authentication_playbook(int(attempts))

            event["evidence"]["source"] = "Simulation manuelle"

            save_event(event)

            st.write("Priorité :", event["priority"])
            st.write("Action :", event["proposed_action"])
            st.success("Événement enregistré.")
    with red_tab:
        render_red_team(root)


def render_incidents(events):

    st.title("Gestion des incidents")
    st.caption("Validation humaine des réponses simulées")

    if "review_notice" in st.session_state:
        st.success(st.session_state.pop("review_notice"))

    if events.empty:
        st.info("Aucun événement enregistré.")
        return

    priorities = st.multiselect(
        "Filtrer par priorité",
        ["LOW", "MEDIUM", "HIGH"],
        default=["MEDIUM", "HIGH"]
    )

    filtered = events[events["priority"].isin(priorities)]

    st.dataframe(filtered[[
        "event_id",
        "event_type",
        "priority",
        "proposed_action",
        "human_decision",
        "result"
    ]], hide_index=True)

    pending = filtered[
        filtered["human_decision"] == "PENDING"
    ]

    if pending.empty:
        st.info("Aucun incident en attente.")
        return

    event_id = st.selectbox(
        "Sélectionner un incident",
        pending["event_id"].tolist()
    )

    event = pending[pending["event_id"] == event_id].iloc[0]

    st.subheader("Détails de l'incident")
    st.write("Priorité :", event["priority"])
    st.write("Action recommandée :", event["proposed_action"])
    st.json(json.loads(event["evidence"]))

    a, b = st.columns(2)

    approved = a.button("Approuver la simulation", type="primary")
    rejected = b.button("Refuser")

    if approved or rejected:
        decision = "APPROVED" if approved else "REJECTED"

        review_event(event_id, decision, "Analyste SOC")

        st.session_state["review_notice"] = (
            "Décision enregistrée dans le journal d'audit."
        )

        st.rerun()
