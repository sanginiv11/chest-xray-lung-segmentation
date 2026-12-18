"""Evaluate the validation-selected checkpoint on an independent paired PNG dataset."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import torch

from .data import SIZE
from .inference import predict
from .report import rows
from .train import metrics, write


def evaluate(study, root, output):
    names = sorted(p.name for p in (root / "images").glob("*.png"))
    masks = sorted(p.name for p in (root / "masks").glob("*.png"))
    if not names or names != masks:
        raise ValueError(
            "Expected paired PNG files with matching names under images/ and masks/"
        )
    seen = set(sum(json.loads((study / "split.json").read_text()).values(), []))
    if seen.intersection(names):
        raise ValueError("Montgomery filenames overlap with this dataset")
    if output.exists():
        raise FileExistsError(output)
    selected = max(rows(study / "summary.csv"), key=lambda r: float(r["val_dice"]))[
        "model"
    ]
    records = []
    for name in names:
        image, mask = [
            cv.imread(str(root / d / name), cv.IMREAD_GRAYSCALE)
            for d in ("images", "masks")
        ]
        if image is None or mask is None or image.shape != mask.shape or not mask.any():
            raise ValueError(f"Invalid pair {name}")
        y = cv.resize(mask, (SIZE, SIZE), interpolation=cv.INTER_NEAREST) > 0
        _, pred, _ = predict(study / f"{selected}.pt", image)
        records.append(dict(case=name, model=selected, **metrics(pred, y)))
    write(output, records)
    print(
        selected,
        len(records),
        "cases, mean Dice",
        sum(r["dice"] for r in records) / len(records),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--study", type=Path, default=Path("runs/study"))
    parser.add_argument("--output", type=Path, default=Path("runs/external.csv"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.study, args.root, args.output)
