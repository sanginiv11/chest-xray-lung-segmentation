"""Compute paired test-case bootstrap contrasts and show typical and worst masks."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import load_case
from .inference import predict
from .train import write


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def contrasts(scores):
    rng = np.random.default_rng(42)
    n = len(next(iter(scores.values())))
    draws = rng.integers(n, size=(10000, n))
    for model in ("unet", "attention"):
        for mode in ("clahe", "wiener"):
            name = f"{model}_{mode}"
            delta = scores[name] - scores[f"{model}_raw"]
            low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            yield dict(
                model=name, mean_dice_difference=delta.mean(), lower=low, upper=high
            )


def report(root):
    summary = rows(root / "summary.csv")
    test = json.loads((root / "split.json").read_text())["test"]
    scores = {}
    for row in summary:
        name = row["model"]
        cases = rows(root / f"{name}_cases.csv")
        if [c["case"] for c in cases] != test:
            raise ValueError("Case ordering or membership differs")
        scores[name] = np.array([float(c["dice"]) for c in cases])
        np.testing.assert_allclose(scores[name].mean(), float(row["dice"]))
    write(root / "contrasts.csv", list(contrasts(scores)))
    selected = max(summary, key=lambda r: float(r["val_dice"]))["model"]
    order = scores[selected].argsort()
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.7), layout="constrained")
    for panels, i, label in zip(
        axes, [order[len(order) // 2], order[0]], ["Median", "Lowest"]
    ):
        x, y = load_case(Path("data"), test[i])
        _, pred, _ = predict(root / f"{selected}.pt", x)
        colors = np.zeros((*y.shape, 3), dtype=np.uint8)
        colors[pred & y] = (50, 190, 166)
        colors[pred & ~y] = (255, 163, 50)
        colors[~pred & y] = (173, 128, 255)
        for ax, data, title in zip(
            panels,
            [x, y, pred, colors],
            [
                label + " Dice case",
                "Reference",
                "Prediction",
                f"Dice {scores[selected][i]:.3f}",
            ],
        ):
            ax.imshow(data, cmap="gray", interpolation="nearest")
            ax.set_title(title, color="#18324a")
            ax.axis("off")
    fig.savefig(root / "errors.png", dpi=150)
    print("Selected by validation Dice:", selected)


if __name__ == "__main__":
    torch.set_num_threads(2)
    report(Path("runs/study"))
