"""Train a linear baseline and a CNN on EMNIST Balanced."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from character_model import CharacterCNN
from data_utils import ROOT, load_dataset

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Use a subset for a quick smoke run")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)

    train_x, train_y, _, _, labels = load_dataset()
    indices = np.arange(len(train_y))
    fit_idx, val_idx = train_test_split(
        indices, test_size=0.1, stratify=train_y, random_state=args.seed
    )
    if args.limit:
        fit_idx, _ = train_test_split(
            fit_idx,
            train_size=min(args.limit, len(fit_idx) - 1),
            stratify=train_y[fit_idx],
            random_state=args.seed,
        )
    print(f"Training {len(fit_idx):,} examples; validating on {len(val_idx):,}", flush=True)

    flat_fit = train_x[fit_idx].reshape(len(fit_idx), -1).astype(np.float32) / 255
    flat_val = train_x[val_idx].reshape(len(val_idx), -1).astype(np.float32) / 255
    baseline = SGDClassifier(loss="log_loss", alpha=0.0001, max_iter=15, random_state=args.seed)
    baseline.fit(flat_fit, train_y[fit_idx])
    baseline_val = scores(train_y[val_idx], baseline.predict(flat_val))
    joblib.dump(baseline, MODEL_DIR / "linear_baseline.joblib", compress=3)
    print(f"Linear baseline validation: {baseline_val}", flush=True)
    del flat_fit, flat_val

    x_fit = torch.from_numpy(train_x[fit_idx].astype(np.float32)[:, None] / 255)
    y_fit = torch.from_numpy(train_y[fit_idx].astype(np.int64))
    x_val = torch.from_numpy(train_x[val_idx].astype(np.float32)[:, None] / 255)
    y_val = train_y[val_idx]
    loader = DataLoader(TensorDataset(x_fit, y_fit), batch_size=args.batch_size, shuffle=True)
    model = CharacterCNN(len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(images)
        model.eval()
        predictions = []
        with torch.inference_mode():
            for batch in x_val.split(512):
                predictions.append(model(batch).argmax(dim=1).numpy())
        validation = scores(y_val, np.concatenate(predictions))
        row = {"epoch": epoch, "train_loss": total_loss / len(fit_idx), **validation}
        history.append(row)
        print(f"Epoch {epoch}/{args.epochs}: {row}", flush=True)
        if validation["accuracy"] > best_accuracy:
            best_accuracy = validation["accuracy"]
            torch.save(
                {"state_dict": model.state_dict(), "labels": labels, "seed": args.seed},
                MODEL_DIR / "character_cnn.pt",
            )
    (RESULT_DIR / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (RESULT_DIR / "training_metadata.json").write_text(
        json.dumps(
            {
                "dataset": "EMNIST Balanced",
                "train_count": len(fit_idx),
                "validation_count": len(val_idx),
                "held_out_test_count": 18800,
                "seed": args.seed,
                "baseline": "SGD logistic regression on flattened 28x28 pixels",
                "model": "Two-convolution CNN",
                "baseline_validation": baseline_val,
                "best_cnn_validation_accuracy": best_accuracy,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
