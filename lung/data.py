from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from scipy.signal import wiener
from sklearn.model_selection import train_test_split

from .download import FOLDERS

MODES = ("raw", "clahe", "wiener")
SIZE = 96


def preprocess(image, mode):
    if mode not in MODES:
        raise ValueError(mode)
    x = cv.resize(image, (SIZE, SIZE), interpolation=cv.INTER_AREA)
    if mode != "raw":
        x = cv.createCLAHE(clipLimit=2.56).apply(x)
    if mode == "wiener":
        with np.errstate(divide="ignore", invalid="ignore"):
            x = wiener(x.astype(float), (5, 5))
        x = np.nan_to_num(x).clip(0, 255)
    return torch.tensor(x, dtype=torch.float32).unsqueeze(0) / 255


def split(names, seed=42):
    ids = [n.split("_")[1] for n in names]
    if len(set(ids)) != len(names):
        raise ValueError("Repeated case ID")
    labels = [n[-5] for n in names]
    train, held, _, labels_held = train_test_split(
        names, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    val, test = train_test_split(
        held, test_size=0.5, stratify=labels_held, random_state=seed
    )
    return dict(train=train, val=val, test=test)


def load_case(root, name):
    images = [
        cv.imread(str(root / folder / name), cv.IMREAD_GRAYSCALE) for folder in FOLDERS
    ]
    if any(x is None or x.shape != images[0].shape for x in images):
        raise ValueError(f"Missing or mismatched data for {name}")
    x, left, right = images
    mask = cv.resize(left | right, (SIZE, SIZE), interpolation=cv.INTER_NEAREST)
    if not mask.any():
        raise ValueError(f"Empty reference for {name}")
    return cv.resize(x, (SIZE, SIZE), interpolation=cv.INTER_AREA), mask > 0


def dataset(root=Path("data")):
    names = sorted(p.name for p in (root / FOLDERS[0]).glob("MCUCXR_*.png"))
    if len(names) != 138:
        raise ValueError(f"Expected 138 images, found {len(names)}")
    parts = split(names)
    return parts, {n: load_case(root, n) for n in names}
