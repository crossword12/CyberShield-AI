import json
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cycler import cycler

plt.style.use("dark_background")

plt.rcParams.update({
    "figure.facecolor": "#0B1220",
    "axes.facecolor": "#0B1220",
    "savefig.facecolor": "#0B1220",
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#CBD5E1",
    "text.color": "#E2E8F0",
    "xtick.color": "#94A3B8",
    "ytick.color": "#94A3B8",
    "grid.color": "#334155",
    "legend.facecolor": "#142033",
    "legend.edgecolor": "#334155",
    "font.size": 11,
    "axes.prop_cycle": cycler(color=[
        "#60A5FA",
        "#FBBF24",
        "#34D399",
        "#FB7185",
        "#A78BFA"
    ])
})

from blue_team.models.mlp_model import MLP

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

data = np.load("data/processed/test.npz")
X, y = data["X"], data["y"]

raw = pd.read_csv("data/processed/test_clean.csv")
X_raw = raw.drop(columns=["label"]).replace([np.inf, -np.inf], np.nan)

results = []
curves = {}

def evaluate(name, predictions, scores):
    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    results.append({
        "model": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions),
        "f1_score": f1_score(y, predictions),
        "roc_auc": roc_auc_score(y, scores),
        "false_positives": int(fp),
        "false_negatives": int(fn)
    })

    curves[name] = roc_curve(y, scores)[:2]

for name, filename in [
    ("Logistic Regression", "logistic_regression.joblib"),
    ("Random Forest", "random_forest.joblib")
]:
    model = joblib.load("blue_team/models/" + filename)
    evaluate(name, model.predict(X), model.predict_proba(X)[:, 1])

isolation = joblib.load("blue_team/models/isolation_forest.joblib")

evaluate(
    "Isolation Forest",
    (isolation.predict(X) == -1).astype(int),
    -isolation.decision_function(X)
)

checkpoint = torch.load(
    "blue_team/models/mlp.pt",
    map_location="cpu",
    weights_only=True
)

mlp = MLP(checkpoint["input_dim"])
mlp.load_state_dict(checkpoint["state_dict"])
mlp.eval()

with torch.no_grad():
    scores = torch.sigmoid(
        mlp(torch.tensor(X, dtype=torch.float32))
    ).numpy()

evaluate("MLP", (scores >= 0.5).astype(int), scores)

pipeline = joblib.load(
    "blue_team/models/random_forest_pipeline.joblib"
)

scores = pipeline.predict_proba(X_raw)[:, 1]

with open("results/metrics/rf_threshold_validation.json") as f:
    config = json.load(f)

threshold = config["optimized"]["threshold"]

evaluate(
    "RF Optimized",
    (scores >= 0.5).astype(int),
    scores
)

evaluate(
    "RF SOC",
    (scores >= threshold).astype(int),
    scores
)

df = pd.DataFrame(results)

print("\n=== COMPARAISON FINALE SUR TEST ===")
print(df.round(4).to_string(index=False))

df.to_csv("results/metrics/final_comparison.csv", index=False)

# Graphique comparatif
df.set_index("model")[
    ["accuracy", "precision", "recall", "f1_score"]
].plot(kind="bar", figsize=(10, 6))

plt.title("Comparaison finale des modeles")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("results/figures/final_comparison.png", dpi=300)
plt.close()

# Courbes ROC
plt.figure(figsize=(10, 6))

for name, (fpr, tpr) in curves.items():
    if name == "RF SOC":
        continue

    auc = df.loc[df["model"] == name, "roc_auc"].iloc[0]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

plt.plot([0, 1], [0, 1], "--", color="gray")
plt.xlabel("Taux de faux positifs")
plt.ylabel("Taux de vrais positifs")
plt.title("Courbes ROC - Test final")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/figures/roc_comparison.png", dpi=300)
plt.close()

print("\nComparaison finale sauvegardee.")
