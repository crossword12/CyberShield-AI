import pandas as pd

from soar.detector import detect_network

data = pd.read_csv(
    "data/processed/validation.csv"
).head(2).copy()

# Une observation originale et une observation invalide
data.loc[1, "dur"] = -1

events = detect_network(data, "Test de la defense")

for event in events:
    print("\n=== EVENEMENT ===")
    print("Type :", event["event_type"])
    print("Detecteur :", event["detector"])
    print("Preuves :", event["evidence"])
    print("Action :", event["proposed_action"])
    print("Decision :", event["human_decision"])
