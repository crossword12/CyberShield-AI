import numpy as np
import pandas as pd

CATEGORICAL = ["proto", "service", "state"]

def validate_inputs(data, required):
    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    issues = [[] for _ in range(len(data))]

    def mark(mask, message):
        for i in np.flatnonzero(np.asarray(mask, dtype=bool)):
            issues[i].append(message)

    numerical = [c for c in required if c not in CATEGORICAL]

    numeric = data[numerical].apply(
        pd.to_numeric,
        errors="coerce"
    )

    mark(
        ~np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1),
        "Valeur numerique invalide"
    )

    for col in CATEGORICAL:
        invalid = (
            data[col].isna()
            | data[col].astype("string").str.strip().eq("")
        )
        mark(invalid.fillna(True), f"{col} manquant")

    for col in [
    "dur", "spkts", "dpkts",
    "sbytes", "dbytes", "rate",
    "sjit", "djit"
    ]:
        if col in numeric.columns:
            mark(
                numeric[col] < 0,
                f"{col} negatif"
            )

    for col in ["sttl", "dttl"]:
        mark(
            (numeric[col] < 0)
            | (numeric[col] > 255)
            | (numeric[col] % 1 != 0),
            f"{col} hors domaine valide"
        )

    mark(
        ~numeric["is_sm_ips_ports"].isin([0, 1]),
        "Indicateur binaire invalide"
    )

    return pd.DataFrame({
        "valid": [len(x) == 0 for x in issues],
        "issues": ["; ".join(x) for x in issues]
    }, index=data.index)
