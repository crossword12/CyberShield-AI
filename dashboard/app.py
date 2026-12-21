import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import altair as alt

from soar.audit import list_events
from dashboard.overview import render_overview
from dashboard.soc_views import render_detection, render_incidents
from dashboard.extra_views import render_experiments, render_audit

st.set_page_config(
    page_title="CyberShield AI",
    page_icon="🛡️",
    layout="wide"
)

st.markdown(
    "<style>" + (ROOT / "dashboard/style.css").read_text() + "</style>",
    unsafe_allow_html=True
)

st.sidebar.markdown(
    '<div class="soc-brand">CyberShield AI</div>'
    '<div class="soc-subtitle">Security Operations Center</div>',
    unsafe_allow_html=True
)

if "soc_page" not in st.session_state:
    st.session_state["soc_page"] = "Vue globale"

def select_page(name):
    st.session_state["soc_page"] = name

navigation = {
    "Vue globale": ":material/dashboard:",
    "Détection": ":material/radar:",
    "Incidents": ":material/warning:",
    "Modèles IA": ":material/psychology:",
    "Robustesse & RL": ":material/verified_user:",
    "Journal d’audit": ":material/history:"
}

st.sidebar.caption("ESPACE DE SUPERVISION")

for i, (name, icon) in enumerate(navigation.items()):
    st.sidebar.button(
        name,
        icon=icon,
        key=f"soc_nav_{i}",
        width="stretch",
        type="primary" if st.session_state["soc_page"] == name
        else "secondary",
        on_click=select_page,
        args=(name,)
    )

page = st.session_state["soc_page"]

st.sidebar.divider()
st.sidebar.markdown(
    '<div class="soc-status">● Mode laboratoire</div>',
    unsafe_allow_html=True
)
st.sidebar.caption("EMSI — IA et cybersécurité")

metrics = pd.read_csv(
    ROOT / "results/metrics/final_comparison.csv"
)

events = pd.DataFrame(list_events())

if page == "Vue globale":
    render_overview(metrics, events)

elif page == "Modèles IA":

    st.title("Performance des modèles IA")
    st.caption("Évaluation sur le jeu de test indépendant")

    st.dataframe(
        metrics.round(4),
        hide_index=True
    )

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.subheader("Comparaison des performances")
        st.image(
            str(ROOT / "results/figures/final_comparison.png"),
            width=600
        )

    with col2:
        st.subheader("Courbes ROC")
        st.image(
            str(ROOT / "results/figures/roc_comparison.png"),
            width=600
        )


elif page == "Détection":
    render_detection(ROOT)

elif page == "Incidents":
    render_incidents(events)


elif page == "Robustesse & RL":
    render_experiments(ROOT)

elif page == "Journal d’audit":
    render_audit()
