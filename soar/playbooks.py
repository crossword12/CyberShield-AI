import uuid
import json
from datetime import datetime, timezone

def create_event(event_type, priority, detector, evidence, action):
    return {
        "event_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "detector": detector,
        "priority": priority,
        "evidence": evidence,
        "proposed_action": action,
        "human_decision": (
            "NOT_REQUIRED" if priority == "LOW" else "PENDING"
        ),
        "mode": "SIMULATION"
    }

def network_playbook(score, threshold):
    if not 0 <= score <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Score ou seuil invalide")

    if score < threshold:
        priority = "LOW"
        action = "Journaliser"
    elif score < 0.85:
        priority = "MEDIUM"
        action = "Ouvrir un ticket et analyser le trafic"
    else:
        priority = "HIGH"
        action = "Escalader a un analyste pour investigation"

    return create_event(
        "NETWORK",
        priority,
        "RF SOC",
        {"score": score, "threshold": threshold},
        action
    )

def authentication_playbook(failed_attempts):
    if failed_attempts < 0:
        raise ValueError("Nombre de tentatives invalide")

    if failed_attempts < 3:
        priority = "LOW"
        action = "Journaliser"
    elif failed_attempts < 5:
        priority = "MEDIUM"
        action = "Examiner les connexions suspectes"
    else:
        priority = "HIGH"
        action = "Proposer un blocage fictif et escalader"

    return create_event(
        "AUTHENTICATION",
        priority,
        "RULE_BASED",
        {"failed_attempts": failed_attempts},
        action
    )

def dns_playbook(dns_queries, dns_responses):
    if not 0 <= dns_responses <= dns_queries:
        raise ValueError("Compteurs DNS invalides")

    unanswered = dns_queries - dns_responses

    response_rate = (
        dns_responses / dns_queries
        if dns_queries > 0 else 0
    )

    if unanswered >= 5 and response_rate < 0.5:

        if unanswered >= 10:
            priority = "HIGH"
            action = "Escalader et examiner les journaux DNS"
        else:
            priority = "MEDIUM"
            action = "Analyser les requetes DNS sans reponse"

    else:
        priority = "LOW"
        action = "Journaliser"

    return create_event(
        "DNS",
        priority,
        "DNS_RULE_BASED",
        {
            "dns_queries": dns_queries,
            "dns_responses": dns_responses,
            "unanswered_queries": unanswered,
            "response_rate": response_rate
        },
        action
    )

if __name__ == "__main__":
    print("=== PLAYBOOK RESEAU - SIMULATION ===")
    print(json.dumps(
        network_playbook(0.92, 0.4514),
        indent=4
    ))

    print("\n=== PLAYBOOK AUTHENTIFICATION - SIMULATION ===")
    print(json.dumps(
        authentication_playbook(7),
        indent=4
    ))
