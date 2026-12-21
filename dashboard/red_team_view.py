import json
import pandas as pd
import streamlit as st

from soar.playbooks import authentication_playbook, dns_playbook
from soar.audit import save_event


def render_red_team(root):

    st.subheader("Collaboration Red Team / Blue Team")
    st.caption("Analyse des traces du laboratoire par règles SOAR")

    scenario = st.radio(
        "Scénario",
        ["Authentification", "DNS"],
        horizontal=True,
        key="red_scenario"
    )

    if scenario == "Authentification":
        filename = "login_sessions.csv"
        metrics_file = "red_team_authentication.json"
    else:
        filename = "network_sessions.csv"
        metrics_file = "red_team_dns.json"

    data = pd.read_csv(root / "data/red_team" / filename)

    with open(root / "results/metrics" / metrics_file) as f:
        metrics = json.load(f)

    a, b, c, d = st.columns(4)

    a.metric("Sessions évaluées", metrics["samples"])
    b.metric("Précision", f"{metrics['precision']:.2%}")
    c.metric("Rappel", f"{metrics['recall']:.2%}")
    d.metric("F1-score", f"{metrics['f1_score']:.2%}")

    st.subheader("Rejouer une session")

    session_id = st.selectbox(
        "Session à analyser",
        data["session_id"].tolist()
    )

    row = data[data["session_id"] == session_id].iloc[0]

    st.dataframe(
        row.drop("label").to_frame().T,
        hide_index=True
    )

    if st.button("Analyser la session Red Team", type="primary"):

        if scenario == "Authentification":
            event = authentication_playbook(
                int(row["failed_attempts"])
            )
        else:
            event = dns_playbook(
                int(row["dns_queries"]),
                int(row["dns_responses"])
            )

        event["evidence"]["source"] = "Red Team"
        event["evidence"]["session_id"] = str(session_id)

        save_event(event)

        prediction = int(event["priority"] != "LOW")

        st.success("Événement enregistré dans le SOAR.")

        a, b, c = st.columns(3)

        a.metric(
            "Classe réelle",
            "Attaque" if row["label"] == 1 else "Normal"
        )
        b.metric(
            "Détection",
            "Suspect" if prediction == 1 else "Normal"
        )
        c.metric("Priorité", event["priority"])

        st.write("Action proposée :", event["proposed_action"])

        if prediction == int(row["label"]):
            st.success("Classification correcte.")
        else:
            st.warning("Erreur de classification.")

