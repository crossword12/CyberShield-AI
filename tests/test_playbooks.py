import pytest

from soar.playbooks import network_playbook, authentication_playbook


@pytest.mark.parametrize("score,expected", [
    (0.10, "LOW"),
    (0.65, "MEDIUM"),
    (0.95, "HIGH")
])
def test_network_priority(score, expected):
    event = network_playbook(score, 0.4514)
    assert event["priority"] == expected
    assert event["mode"] == "SIMULATION"


@pytest.mark.parametrize("attempts,expected", [
    (1, "LOW"),
    (4, "MEDIUM"),
    (7, "HIGH")
])
def test_authentication_priority(attempts, expected):
    event = authentication_playbook(attempts)
    assert event["priority"] == expected


def test_invalid_score():
    with pytest.raises(ValueError):
        network_playbook(1.5, 0.4514)


def test_invalid_attempts():
    with pytest.raises(ValueError):
        authentication_playbook(-1)
