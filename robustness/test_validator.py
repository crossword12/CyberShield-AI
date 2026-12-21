import joblib
import pandas as pd

from robustness.input_validator import validate_inputs

model = joblib.load(
    "blue_team/models/random_forest_pipeline.joblib"
)

required = list(model.feature_names_in_)

data = pd.read_csv("data/processed/validation.csv")

# Verification sur les observations originales
result = validate_inputs(data, required)

print("=== DONNEES ORIGINALES ===")
print("Observations conformes :", result["valid"].sum())
print("Observations signalees :", (~result["valid"]).sum())

# Exemples volontairement invalides pour tester le controle
samples = data.head(3).copy().reset_index(drop=True)

samples.loc[0, "dur"] = -1
samples.loc[1, "sttl"] = 300
samples.loc[2, "sbytes"] = -50

print("\n=== TEST DE LA DEFENSE ===")
print(validate_inputs(samples, required).to_string(index=False))
