"""Measure how training set size affects the same CNN architecture."""

import argparse
import json

import numpy as np
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from character_model import CharacterCNN
from data_utils import ROOT, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 < args.fraction < 1:
        parser.error("--fraction must be between 0 and 1")
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train_x, train_y, _, _, labels = load_dataset()
    fit_idx, val_idx = train_test_split(
        np.arange(len(train_y)), test_size=0.1, stratify=train_y, random_state=42
    )
    small_idx, _ = train_test_split(
        fit_idx, train_size=args.fraction, stratify=train_y[fit_idx], random_state=42
    )
    x_fit = torch.from_numpy(train_x[small_idx].astype(np.float32)[:, None] / 255)
    y_fit = torch.from_numpy(train_y[small_idx].astype(np.int64))
    x_val = torch.from_numpy(train_x[val_idx].astype(np.float32)[:, None] / 255)
    loader = DataLoader(TensorDataset(x_fit, y_fit), batch_size=256, shuffle=True)
    model = CharacterCNN(len(labels))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, targets in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimizer.step()
        model.eval()
        predictions = []
        with torch.inference_mode():
            for batch in x_val.split(512):
                predictions.append(model(batch).argmax(dim=1).numpy())
        accuracy = float(accuracy_score(train_y[val_idx], np.concatenate(predictions)))
        history.append({"epoch": epoch, "validation_accuracy": accuracy})
        print(f"{epoch}/{args.epochs}: validation accuracy {accuracy:.4f}", flush=True)
    full_history = json.loads((ROOT / "results" / "training_history.json").read_text(encoding="utf-8"))
    result = {
        "comparison": "Training data size, same CNN and epoch budget",
        "reduced_train_count": len(small_idx),
        "full_train_count": len(fit_idx),
        "validation_count": len(val_idx),
        "reduced_best_validation_accuracy": max(row["validation_accuracy"] for row in history),
        "full_best_validation_accuracy": max(row["accuracy"] for row in full_history),
        "reduced_history": history,
    }
    (ROOT / "results" / "ablation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
