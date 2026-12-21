import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(__file__).resolve().parent / "audit.db"

def initialize_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                event_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                event_type TEXT NOT NULL,
                detector TEXT NOT NULL,
                priority TEXT NOT NULL,
                evidence TEXT NOT NULL,
                proposed_action TEXT NOT NULL,
                human_decision TEXT NOT NULL,
                mode TEXT NOT NULL,
                result TEXT NOT NULL
            )
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                operation TEXT NOT NULL,
                actor TEXT NOT NULL,
                details TEXT NOT NULL
            )
        """)

def save_event(event):
    initialize_db()

    result = (
        "JOURNALIZED"
        if event["human_decision"] == "NOT_REQUIRED"
        else "WAITING_FOR_REVIEW"
    )

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO events
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            event["event_id"],
            event["timestamp"],
            event["event_type"],
            event["detector"],
            event["priority"],
            json.dumps(event["evidence"]),
            event["proposed_action"],
            event["human_decision"],
            event["mode"],
            result
        ))

        conn.execute("""
            INSERT INTO audit_history
            (event_id, timestamp, operation, actor, details)
            VALUES (?, ?, ?, ?, ?)
        """, (
            event["event_id"],
            event["timestamp"],
            "EVENT_CREATED",
            "SOAR",
            result
        ))

def review_event(event_id, decision, actor):
    if decision not in ["APPROVED", "REJECTED"]:
        raise ValueError("Decision invalide")

    result = (
        "SIMULATED_ACTION_APPROVED"
        if decision == "APPROVED"
        else "SIMULATED_ACTION_REJECTED"
    )

    with sqlite3.connect(DB_PATH) as conn:

        cursor = conn.execute("""
            UPDATE events
            SET human_decision = ?, result = ?
            WHERE event_id = ? AND human_decision = 'PENDING'
        """, (decision, result, event_id))

        if cursor.rowcount != 1:
            raise ValueError("Evenement absent ou deja examine")

        conn.execute("""
            INSERT INTO audit_history
            (event_id, timestamp, operation, actor, details)
            VALUES (?, ?, ?, ?, ?)
        """, (
            event_id,
            datetime.now(timezone.utc).isoformat(),
            "HUMAN_REVIEW",
            actor,
            result
        ))

def list_events():
    initialize_db()

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT * FROM events
            ORDER BY timestamp DESC
        """).fetchall()

        return [dict(row) for row in rows]
