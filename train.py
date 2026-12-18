"""Quick, Draw! doodle classifier (PyTorch).

Usage:
    1. Put your downloaded .npy files (cat.npy, house.npy, ...) in one folder.
    2. Set DATA_DIR below (or pass it: python train.py path/to/folder).
    3. Run: python train.py

Outputs (saved next to this script):
    doodle_cnn.pt          model weights + class names (for the Gradio demo)
    loss_curve.png         train loss / test accuracy per epoch
    confusion_matrix.png   which doodles get mixed up
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------- settings ------------------------------------
DATA_DIR = Path("data")
CATEGORIES = None          # e.g. ["cat", "house", "star"]; None = use every .npy in DATA_DIR
SAMPLES_PER_CLASS = 10_000
TEST_FRACTION = 0.1
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
SEED = 0
# ---------------------------------------------------------------------------

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using device: {device}")


# ----------------------------- data ----------------------------------------
def load_data():
    files = sorted(DATA_DIR.glob("*.npy"))
    if CATEGORIES is not None:
        files = [DATA_DIR / f"{c}.npy" for c in CATEGORIES]
    if not files:
        raise SystemExit(f"No .npy files found in {DATA_DIR.resolve()}")

    class_names, xs, ys = [], [], []
    for label, f in enumerate(files):
        arr = np.load(f)[:SAMPLES_PER_CLASS]            # (N, 784) uint8
        xs.append(arr)
        ys.append(np.full(len(arr), label, dtype=np.int64))
        class_names.append(f.stem)
        print(f"  {f.stem:<15} {len(arr)} images")

    x = np.concatenate(xs).reshape(-1, 1, 28, 28).astype(np.float32) / 255.0
    y = np.concatenate(ys)

    perm = rng.permutation(len(x))
    x, y = x[perm], y[perm]
    n_test = int(len(x) * TEST_FRACTION)
    x_test, y_test = x[:n_test], y[:n_test]
    x_train, y_train = x[n_test:], y[n_test:]
    return class_names, (x_train, y_train), (x_test, y_test)


print("Loading data...")
class_names, (x_train, y_train), (x_test, y_test) = load_data()
num_classes = len(class_names)
print(f"Train: {len(x_train)}  Test: {len(x_test)}  Classes: {num_classes}")

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
    batch_size=BATCH_SIZE, shuffle=True,
)
test_loader = DataLoader(
    TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test)),
    batch_size=256,
)


# ----------------------------- model ---------------------------------------
class DoodleCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(1, 32),     # 28x28 -> 14x14
            block(32, 64),    # 14x14 -> 7x7
            block(64, 128),   # 7x7   -> 3x3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 3 * 3, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = DoodleCNN(num_classes).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


# ----------------------------- training ------------------------------------
def evaluate():
    model.eval()
    correct, preds_all, labels_all = 0, [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb).argmax(dim=1)
            correct += (preds == yb).sum().item()
            preds_all.append(preds.cpu())
            labels_all.append(yb.cpu())
    acc = correct / len(test_loader.dataset)
    return acc, torch.cat(preds_all).numpy(), torch.cat(labels_all).numpy()


train_losses, test_accs = [], []
best_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    running, n = 0.0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        running += loss.item() * len(xb)
        n += len(xb)

    epoch_loss = running / n
    acc, preds, labels = evaluate()
    train_losses.append(epoch_loss)
    test_accs.append(acc)
    print(f"Epoch {epoch}/{EPOCHS}  train loss {epoch_loss:.4f}  test acc {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        torch.save(
            {"state_dict": model.state_dict(), "class_names": class_names},
            "doodle_cnn.pt",
        )

print(f"\nBest test accuracy: {best_acc:.4f}  (model saved to doodle_cnn.pt)")


# ----------------------------- plots ---------------------------------------
# Loss / accuracy curves
fig, ax1 = plt.subplots(figsize=(6, 4))
ax1.plot(range(1, EPOCHS + 1), train_losses, "o-", color="tab:red")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Train loss", color="tab:red")
ax2 = ax1.twinx()
ax2.plot(range(1, EPOCHS + 1), test_accs, "s-", color="tab:blue")
ax2.set_ylabel("Test accuracy", color="tab:blue")
fig.tight_layout()
fig.savefig("loss_curve.png", dpi=150)

# Confusion matrix (from the final epoch's predictions)
cm = np.zeros((num_classes, num_classes), dtype=int)
for t, p in zip(labels, preds):
    cm[t, p] += 1
cm_norm = cm / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm_norm, cmap="Blues")
ax.set_xticks(range(num_classes))
ax.set_yticks(range(num_classes))
ax.set_xticklabels(class_names, rotation=45, ha="right")
ax.set_yticklabels(class_names)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
fig.colorbar(im, ax=ax, fraction=0.046)
fig.tight_layout()
fig.savefig("confusion_matrix.png", dpi=150)
print("Saved loss_curve.png and confusion_matrix.png")