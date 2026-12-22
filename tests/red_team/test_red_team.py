
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data" / "red_team"
RESULTS = ROOT / "results" / "red_team"
MODELS = ROOT / "red_team" / "assistant" / "models"


def test_login_events():
    df = pd.read_csv(DATA / "login_events.csv")

    assert len(df) == 462
    assert not df.isna().any().any()
    assert not df.duplicated().any()


def test_login_sessions():
    df = pd.read_csv(DATA / "login_sessions.csv")

    assert len(df) == 100
    assert df["label"].value_counts().to_dict() == {
        0: 75, 1: 25
    }


def test_login_consistency():
    df = pd.read_csv(DATA / "login_sessions.csv")

    assert (
        df["failed_attempts"] +
        df["successful_attempts"]
        == df["total_attempts"]
    ).all()

    assert df["failure_rate"].between(0, 1).all()


def test_network_capture():
    pcap = DATA / "network_traffic.pcap"
    packets = pd.read_csv(DATA / "network_packets.csv")

    assert pcap.exists()
    assert pcap.stat().st_size > 0
    assert len(packets) == 1015


def test_network_consistency():
    df = pd.read_csv(DATA / "network_sessions.csv")

    assert len(df) == 100

    assert (
        df["dns_responses"] +
        df["unanswered_queries"]
        == df["dns_queries"]
    ).all()

    assert df["response_rate"].between(0, 1).all()


def test_model_features():
    for name in ["authentication", "dns"]:

        bundle = joblib.load(
            MODELS / f"{name}_model.joblib"
        )

        features = bundle["features"]

        forbidden = [
            "label",
            "session_id",
            "client_ip",
            "source_ip",
            "username"
        ]

        assert not set(features).intersection(forbidden)
        assert bundle["model"].n_features_in_ == len(features)


def test_assistant_recommendations():
    df = pd.read_csv(
        RESULTS / "assistant_recommendations.csv"
    )

    assert len(df) == 60
    assert df["suspicion_score"].between(0, 100).all()
    assert df["priority"].isin([
        "Faible", "Moyenne", "Elevee"
    ]).all()

    assert df["explanation"].notna().all()


def test_perturbation_constraints():

    reference = pd.read_csv(
        ROOT / "robustness" /
        "blue_team_reference" /
        "data/processed/validation.csv"
    )

    for percent in [5, 10, 20]:

        variant = pd.read_csv(
            ROOT / "robustness" /
            "red_team" / "validation_variants" /
            f"validation_{percent:02d}.csv"
        )

        unchanged = [
            c for c in reference.columns
            if c not in ["sjit", "djit"]
        ]

        pd.testing.assert_frame_equal(
            reference[unchanged],
            variant[unchanged]
        )

        original = reference[
            ["sjit", "djit"]
        ].to_numpy()

        modified = variant[
            ["sjit", "djit"]
        ].to_numpy()

        assert (modified >= 0).all()

        assert np.all(
            np.abs(modified - original)
            <= original * (percent / 100) + 1e-9
        )
