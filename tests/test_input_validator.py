import pytest
import pandas as pd

from robustness.input_validator import validate_inputs


@pytest.fixture
def sample():
    return pd.DataFrame([{
        "proto": "tcp",
        "service": "http",
        "state": "FIN",
        "dur": 1.0,
        "spkts": 10,
        "dpkts": 8,
        "sbytes": 500,
        "dbytes": 300,
        "rate": 18.0,
        "sttl": 64,
        "dttl": 64,
        "is_sm_ips_ports": 0
    }])


def test_valid_input(sample):
    result = validate_inputs(sample, list(sample.columns))
    assert bool(result.iloc[0]["valid"])


@pytest.mark.parametrize("column,value", [
    ("dur", -1),
    ("sttl", 300),
    ("sbytes", -50)
])
def test_invalid_input(sample, column, value):
    sample.loc[0, column] = value

    result = validate_inputs(sample, list(sample.columns))

    assert not bool(result.iloc[0]["valid"])


def test_missing_column(sample):
    required = list(sample.columns)

    with pytest.raises(ValueError):
        validate_inputs(sample.drop(columns=["dur"]), required)

@pytest.mark.parametrize("column,value", [
    ("sjit", -1.0),
    ("djit", -1.0),
    ("sjit", float("inf"))
])
def test_invalid_jitter(sample, column, value):

    sample["sjit"] = 0.5
    sample["djit"] = 0.5
    sample.loc[0, column] = value

    result = validate_inputs(
        sample,
        list(sample.columns)
    )

    assert not bool(result.loc[0, "valid"])


def test_missing_required_jitter(sample):

    required = list(sample.columns) + ["sjit"]

    with pytest.raises(ValueError, match="sjit"):
        validate_inputs(sample, required)