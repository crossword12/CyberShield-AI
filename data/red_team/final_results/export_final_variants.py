from pathlib import Path
import pandas as pd

from generate_perturbations import perturb_measurements

ROOT = Path(__file__).resolve().parents[2]

REFERENCE = ROOT / "robustness/blue_team_reference"

OUTPUT = ROOT / "robustness/red_team/test_variants"

OUTPUT.mkdir(parents=True, exist_ok=True)

original = pd.read_csv(
    REFERENCE / "data/processed/test_clean.csv"
)

for intensity in [5, 10, 20]:

    variant, changed_rows = perturb_measurements(
        original, intensity / 100
    )

    filename = OUTPUT / f"test_{intensity:02d}.csv"

    variant.to_csv(filename, index=False)

    print("Fichier genere :", filename.name)
    print("Observations :", len(variant))
    print("Observations modifiees :", changed_rows)
    print()

print("Export termine avec succes.")