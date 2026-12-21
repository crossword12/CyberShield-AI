from soar.playbooks import network_playbook
from soar.audit import save_event, review_event, list_events

event = network_playbook(0.92, 0.4514)

save_event(event)

print("=== NOUVELLE ALERTE ===")
print("Priorite :", event["priority"])
print("Action :", event["proposed_action"])

choice = input("\nApprouver (A) ou refuser (R) : ").strip().upper()

if choice == "A":
    review_event(event["event_id"], "APPROVED", "Analyste")
elif choice == "R":
    review_event(event["event_id"], "REJECTED", "Analyste")
else:
    print("Alerte conservee en attente.")

print("\n=== JOURNAL DES EVENEMENTS ===")

for row in list_events():
    print(row["timestamp"], "|", row["event_type"],
          "|", row["human_decision"], "|", row["result"])
