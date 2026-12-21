import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from soar.playbooks import network_playbook, create_event
from soar.audit import save_event
from robustness.input_validator import validate_inputs

ROOT = Path(__file__).resolve().parents[1]

def detect_network(data, source="UNSW-NB15"):
    model = joblib.load(
        ROOT / "blue_team/models/random_forest_pipeline.joblib"
    )

    with open(ROOT / "results/metrics/rf_threshold_validation.json") as f:
        threshold = json.load(f)["optimized"]["threshold"]

    required = list(model.feature_names_in_)
    validation = validate_inputs(data, required)

    valid = validation["valid"].to_numpy()
    scores = np.full(len(data), np.nan)

    # Seules les observations conformes sont analysees
    if valid.any():
        X = data.iloc[np.flatnonzero(valid)][required].copy()

        for col in required:
            if col not in ["proto", "service", "state"]:
                X[col] = pd.to_numeric(X[col])

        scores[valid] = model.predict_proba(X)[:, 1]

    events = []

    for position, index in enumerate(data.index):
        if valid[position]:
            event = network_playbook(
                float(scores[position]),
                threshold
            )
        else:
            event = create_event(
                "INPUT_VALIDATION",
                "MEDIUM",
                "INPUT_VALIDATOR",
                {
                    "issues": validation.iloc[position]["issues"],
                    "prediction": "NOT_PERFORMED"
                },
                "Isoler la donnee et demander une verification"
            )

        event["evidence"]["source"] = source
        event["evidence"]["observation"] = str(index)

        save_event(event)
        events.append(event)

    return events
