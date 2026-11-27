"""Evaluate the frozen models once on the untouched EMNIST test split."""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from character_model import CharacterCNN
from data_utils import ROOT, load_dataset
from train import MODEL_DIR, RESULT_DIR, scores


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    _, _, test_x, test_y, labels = load_dataset()
    baseline = joblib.load(MODEL_DIR / "linear_baseline.joblib")
    checkpoint = torch.load(MODEL_DIR / "character_cnn.pt", map_location="cpu", weights_only=True)
    if checkpoint["labels"] != labels:
        raise ValueError("Model label mapping does not match the dataset")
    model = CharacterCNN(len(labels))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    baseline_pred = baseline.predict(test_x.reshape(len(test_x), -1).astype(np.float32) / 255)
    cnn_pred = []
    with torch.inference_mode():
        for start in range(0, len(test_x), 512):
            batch = torch.from_numpy(test_x[start : start + 512].astype(np.float32)[:, None] / 255)
            cnn_pred.append(model(batch).argmax(dim=1).numpy())
    cnn_pred = np.concatenate(cnn_pred)
    report = {
        "dataset": "EMNIST Balanced official test split",
        "test_count": len(test_y),
        "linear_baseline": scores(test_y, baseline_pred),
        "cnn": scores(test_y, cnn_pred),
        "cnn_per_class": classification_report(
            test_y, cnn_pred, labels=list(range(len(labels))), target_names=labels,
            output_dict=True, zero_division=0,
        ),
        "limitations": [
            "Character-level only; no word segmentation or recognition.",
            "Some upper/lower case characters are merged by EMNIST Balanced.",
            "User-drawn characters may differ from EMNIST's scanned handwriting.",
        ],
    }
    RESULT_DIR.mkdir(exist_ok=True)
    (RESULT_DIR / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    matrix = confusion_matrix(test_y, cnn_pred, labels=list(range(len(labels))))
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(matrix, cmap="Blues")
    ax.set(title="EMNIST Balanced test confusion matrix", xlabel="Predicted", ylabel="Actual")
    ax.set_xticks(range(len(labels)), labels, fontsize=6, rotation=90)
    ax.set_yticks(range(len(labels)), labels, fontsize=6)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    wrong = np.flatnonzero(cnn_pred != test_y)[:25]
    fig, axes = plt.subplots(5, 5, figsize=(8, 8))
    for ax, index in zip(axes.flat, wrong):
        ax.imshow(test_x[index], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{labels[int(test_y[index])]} → {labels[int(cnn_pred[index])]}", fontsize=9)
        ax.axis("off")
    fig.suptitle("First 25 incorrect test predictions")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "error_examples.png", dpi=180)
    plt.close(fig)
    history = json.loads((RESULT_DIR / "training_history.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot([row["epoch"] for row in history], [row["accuracy"] for row in history], marker="o", color="black")
    ax.set(xlabel="Epoch", ylabel="Validation accuracy", title="CNN learning curve")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "learning_curve.png", dpi=180)
    plt.close(fig)
    print(json.dumps({key: report[key] for key in ("test_count", "linear_baseline", "cnn")}, indent=2))


if __name__ == "__main__":
    main()
