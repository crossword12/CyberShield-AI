
from pathlib import Path

import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

REFERENCE = ROOT / "robustness" / "blue_team_reference"

OUTPUT = (
    ROOT / "robustness" /
    "red_team" / "validation_variants"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

FEATURES = ["sjit", "djit"]
LEVELS = [0.05, 0.10, 0.20]
SEED = 42


def perturb_measurements(df, level, seed=SEED):

    rng = np.random.default_rng(seed)

    result = df.copy(deep=True)

    original = df[FEATURES].to_numpy(dtype=float)

    assert np.isfinite(original).all()
    assert (original >= 0).all()

    noise = rng.uniform(
        -1, 1, size=original.shape
    )

    modified = original * (1 + level * noise)

    # Verification des contraintes
    assert np.isfinite(modified).all()
    assert (modified >= 0).all()

    assert np.all(
        np.abs(modified - original)
        <= level * original + 1e-9
    )

    # Preservation des valeurs nulles
    assert np.all(
        modified[original == 0] == 0
    )

    for index, column in enumerate(FEATURES):
        result[column] = modified[:, index]

    # Verification des variables non modifiees
    unchanged = [
        column for column in df.columns
        if column not in FEATURES
    ]

    pd.testing.assert_frame_equal(
        df[unchanged],
        result[unchanged]
    )

    changed_rows = np.any(
        modified != original,
        axis=1
    ).sum()

    return result, int(changed_rows)


if __name__ == "__main__":

    df = pd.read_csv(
        REFERENCE / "data/processed/validation.csv"
    )

    print("=" * 55)
    print("PERTURBATIONS CONTROLEES DES MESURES RESEAU")
    print("=" * 55)

    print("Observations :", len(df))
    print("Variables concernees :", FEATURES)

    for level in LEVELS:

        variant, changed_rows = perturb_measurements(
            df, level
        )

        percent = int(level * 100)

        filename = (
            OUTPUT / f"validation_{percent:02d}.csv"
        )

        variant.to_csv(filename, index=False)

        print(f"\nIntensite : +/- {percent}%")
        print("Observations modifiees :", changed_rows)
        print("Contraintes verifiees : OK")
        print("Etiquettes conservees : OK")
        print("Fichier genere :", filename.name)

    print("\nJeu de test final non utilise.")
    print("=" * 55)
