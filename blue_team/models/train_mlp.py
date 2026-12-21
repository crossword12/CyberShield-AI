import json
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)

from mlp_model import MLP

torch.manual_seed(42)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Device :", device)

train = np.load("data/processed/train.npz")
val = np.load("data/processed/validation.npz")

X_train = torch.tensor(train["X"], dtype=torch.float32)
y_train = torch.tensor(train["y"], dtype=torch.float32)

X_val = torch.tensor(val["X"], dtype=torch.float32)
y_val = val["y"]

loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=512,
    shuffle=True
)

model = MLP(X_train.shape[1]).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

loss_history = []
f1_history = []
best_f1 = -1
best_state = None
best_epoch = 0

start = time.perf_counter()

print("\n=== ENTRAINEMENT MLP ===")

for epoch in range(15):

    model.train()
    total_loss = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)

    avg_loss = total_loss / len(X_train)

    model.eval()

    with torch.no_grad():
        probabilities = torch.cat([
            torch.sigmoid(model(batch.to(device))).cpu()
            for batch in X_val.split(512)
        ]).numpy()

    predictions = (probabilities >= 0.5).astype(int)
    current_f1 = f1_score(y_val, predictions)

    loss_history.append(avg_loss)
    f1_history.append(current_f1)

    if current_f1 > best_f1:
        best_f1 = current_f1
        best_epoch = epoch + 1
        best_state = {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()
        }

    print(f"Epoch {epoch+1}/15 | Loss : {avg_loss:.4f} | F1 : {current_f1:.4f}")

duration = time.perf_counter() - start

model.load_state_dict(best_state)
model.eval()

with torch.no_grad():
    probabilities = torch.cat([
        torch.sigmoid(model(batch.to(device))).cpu()
        for batch in X_val.split(512)
    ]).numpy()

predictions = (probabilities >= 0.5).astype(int)

matrix = confusion_matrix(y_val, predictions, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()

metrics = {
    "model": "MLP",
    "dataset": "validation",
    "accuracy": accuracy_score(y_val, predictions),
    "precision": precision_score(y_val, predictions),
    "recall": recall_score(y_val, predictions),
    "f1_score": f1_score(y_val, predictions),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "training_time": duration,
    "best_epoch": best_epoch,
    "device": str(device)
}

print("\n=== RESULTATS MLP ===")

for key, value in metrics.items():
    print(f"{key}: {value}")

print(classification_report(
    y_val, predictions,
    target_names=["Normal", "Attaque"]
))

torch.save(
    {
        "state_dict": best_state,
        "input_dim": X_train.shape[1]
    },
    "blue_team/models/mlp.pt"
)

with open("results/metrics/mlp_validation.json", "w") as f:
    json.dump(metrics, f, indent=4)

ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=["Normal", "Attaque"]
).plot(cmap="Blues")

plt.title("MLP - Validation")
plt.tight_layout()
plt.savefig("results/figures/mlp_confusion.png", dpi=300)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(loss_history, marker="o")
axes[0].set_title("Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].grid(True)

axes[1].plot(f1_history, marker="o", color="green")
axes[1].set_title("Validation F1-score")
axes[1].set_xlabel("Epoch")
axes[1].grid(True)

plt.tight_layout()
plt.savefig("results/figures/mlp_learning_curves.png", dpi=300)
plt.close()

print("\nModele, metriques et graphiques sauvegardes.")
