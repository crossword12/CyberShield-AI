import joblib
import numpy as np
import pandas as pd

from robustness.input_validator import validate_inputs

model = joblib.load(
    "blue_team/models/random_forest_pipeline.joblib"
)

required = list(model.feature_names_in_)

original = pd.read_csv("data/processed/validation.csv")

results = []

for intensity in [0, 5, 10, 20]:

    if intensity == 0:
        data = original.copy()
    else:
        data = pd.read_csv(
            f"data/red_team/robustness/validation_{intensity:02d}.csv"
        )

        pd.testing.assert_frame_equal(
            original.drop(columns=["sjit", "djit"]),
            data.drop(columns=["sjit", "djit"]),
            check_dtype=False,
            check_exact=False,
            rtol=1e-9,
            atol=1e-12
        )

    validation = validate_inputs(data, required)

    results.append({
        "intensity": intensity,
        "observations": len(data),
        "valid": int(validation["valid"].sum()),
        "rejected": int((~validation["valid"]).sum())
    })

summary = pd.DataFrame(results)

print("=== VALIDATION DES DONNEES RED TEAM ===")
print(summary.to_string(index=False))

summary.to_csv(
    "results/metrics/input_guard_robustness.csv",
    index=False
)

controls = original.head(3).copy().reset_index(drop=True)

controls.loc[0, "sjit"] = -1
controls.loc[1, "djit"] = -1
controls.loc[2, "sjit"] = np.inf

print("\n=== CONTROLES INVALIDES ===")
print(validate_inputs(controls, required))

print("\nControle termine.")
