import itertools
import json
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

states = list(itertools.product(
    range(3), range(2), range(2)
))

actions = ["IGNORER", "ANALYSER", "ESCALADER"]
severity_names = ["LOW", "MEDIUM", "HIGH"]

q_table = np.zeros((len(states), len(actions)))
visits = np.zeros_like(q_table)

# Probabilites fictives dans l'environnement simule
attack_probabilities = [
    [0.05, 0.20],
    [0.20, 0.65],
    [0.55, 0.90]
]

def reward(action, attack, cost):
    if action == 0:
        return -12 if attack else 2

    if action == 1:
        return (5 if attack else 1) - (1 + 2 * cost)

    return (10 if attack else -6) - (2 + 2 * cost)

episodes = 20000

print("=== ENTRAINEMENT Q-LEARNING ===")

for episode in range(episodes):

    state_id = rng.integers(len(states))
    severity, confidence, cost = states[state_id]

    attack = rng.random() < attack_probabilities[severity][confidence]

    epsilon = max(0.05, 1 - episode / episodes)

    if rng.random() < epsilon:
        action = rng.integers(len(actions))
    else:
        action = np.argmax(q_table[state_id])

    r = reward(action, attack, cost)

    visits[state_id, action] += 1
    alpha = 1 / np.sqrt(visits[state_id, action])

    # Un episode correspond au traitement d'une alerte
    q_table[state_id, action] += alpha * (
        r - q_table[state_id, action]
    )

print("\n=== POLITIQUE APPRISE ===")

policy = []

for i, (severity, confidence, cost) in enumerate(states):
    action = int(np.argmax(q_table[i]))

    row = {
        "severity": severity_names[severity],
        "confidence": "HIGH" if confidence else "LOW",
        "cost": "HIGH" if cost else "LOW",
        "action": actions[action]
    }

    policy.append(row)
    print(row)

# Comparaison avec une politique fixe
# Evaluation sur de nouveaux episodes simules
eval_rng = np.random.default_rng(123)

rl_rewards = []
baseline_rewards = []

for _ in range(2000):
    state_id = eval_rng.integers(len(states))

    severity, confidence, cost = states[state_id]

    attack = (
        eval_rng.random()
        < attack_probabilities[severity][confidence]
    )

    rl_action = int(np.argmax(q_table[state_id]))
    baseline_action = severity

    rl_rewards.append(reward(rl_action, attack, cost))
    baseline_rewards.append(reward(baseline_action, attack, cost))

results = {
    "training_episodes": episodes,
    "evaluation_episodes": 2000,
    "q_learning_mean_reward": float(np.mean(rl_rewards)),
    "baseline_mean_reward": float(np.mean(baseline_rewards))
}

print("\n=== COMPARAISON DES POLITIQUES ===")
print(json.dumps(results, indent=4))

pd.DataFrame(policy).to_csv(
    "results/metrics/q_learning_policy.csv",
    index=False
)

with open("results/metrics/q_learning.json", "w") as f:
    json.dump(results, f, indent=4)

np.save("results/metrics/q_table.npy", q_table)

print("\nMini-experience terminee.")
