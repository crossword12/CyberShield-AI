import pytest
import sqlite3

from soar import audit
from soar.playbooks import network_playbook


@pytest.fixture
def temporary_db(tmp_path, monkeypatch):
    path = tmp_path / "test_audit.db"
    monkeypatch.setattr(audit, "DB_PATH", path)
    return path


@pytest.mark.parametrize("decision", ["APPROVED", "REJECTED"])
def test_human_review(temporary_db, decision):
    event = network_playbook(0.95, 0.4514)

    audit.save_event(event)
    audit.review_event(event["event_id"], decision, "Test analyst")

    records = audit.list_events()

    assert len(records) == 1
    assert records[0]["human_decision"] == decision

    with sqlite3.connect(temporary_db) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM audit_history"
        ).fetchone()[0]

    assert count == 2


def test_duplicate_review(temporary_db):
    event = network_playbook(0.95, 0.4514)

    audit.save_event(event)
    audit.review_event(event["event_id"], "APPROVED", "Test")

    with pytest.raises(ValueError):
        audit.review_event(event["event_id"], "REJECTED", "Test")
