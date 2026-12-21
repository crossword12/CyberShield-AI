import pytest

from soar.playbooks import dns_playbook


@pytest.mark.parametrize(
    "queries,responses,expected",
    [
        (3, 2, "LOW"),
        (10, 4, "MEDIUM"),
        (20, 2, "HIGH"),
        (0, 0, "LOW")
    ]
)
def test_dns_priority(queries, responses, expected):

    event = dns_playbook(queries, responses)

    assert event["priority"] == expected
    assert event["event_type"] == "DNS"
    assert event["mode"] == "SIMULATION"

    assert event["human_decision"] == (
        "NOT_REQUIRED" if expected == "LOW"
        else "PENDING"
    )


@pytest.mark.parametrize(
    "queries,responses",
    [
        (-1, 0),
        (5, 6),
        (5, -1)
    ]
)
def test_invalid_dns_counters(queries, responses):

    with pytest.raises(ValueError):
        dns_playbook(queries, responses)
