import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.nn import functional as F

from .data import MODES, SIZE, dataset, preprocess
from .model import UNet


def dice(p, y):
    dims = (1, 2, 3)
    return (2 * (p * y).sum(dims) + 1e-6) / ((p + y).sum(dims) + 1e-6)


def metrics(p, y):
    p, y = p.astype(bool), y.astype(bool)
    tp = int((p & y).sum())
    count = int(p.sum() + y.sum())
    if not count:
        raise ValueError("Both masks empty")
    hd = None
    if p.any() and y.any():
        a, b = p ^ binary_erosion(p), y ^ binary_erosion(y)
        hd = float(
            np.percentile(
                np.r_[distance_transform_edt(~a)[b], distance_transform_edt(~b)[a]], 95
            )
        )
    return dict(
        dice=2 * tp / count,
        iou=tp / (count - tp),
        precision=tp / max(int(p.sum()), 1),
        recall=tp / max(int(y.sum()), 1),
        hd95_px=hd,
    )


def fit(model, train, val, epochs, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    rng = torch.Generator().manual_seed(seed)
    best, history = -1, []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for idx in torch.randperm(len(train[0]), generator=rng).split(8):
            x, y = (t[idx] for t in train)
            flip = torch.rand(len(idx), generator=rng) < 0.5
            x[flip], y[flip] = x[flip].flip(-1), y[flip].flip(-1)
            optimizer.zero_grad()
            z = model(x)
            loss = (
                F.binary_cross_entropy_with_logits(z, y)
                + 1
                - dice(z.sigmoid(), y).mean()
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        schedule.step()
        model.eval()
        with torch.no_grad():
            score = dice((model(val[0]) >= 0).float(), val[1]).mean().item()
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_dice=score))
        if score > best:
            best, chosen = score, epoch
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - chosen >= 5:
            break
    model.load_state_dict(weights)
    return chosen, history


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/study"))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    parts, cases = dataset()
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    (out / "split.json").write_text(json.dumps(parts, indent=2) + "\n")
    results = []
    for mode in MODES:
        tensors = {}
        for phase, names in parts.items():
            xs = torch.stack([preprocess(cases[n][0], mode) for n in names])
            ys = torch.tensor(np.stack([cases[n][1] for n in names])).float()[:, None]
            tensors[phase] = xs, ys
        for attention in (False, True):
            name = ("attention" if attention else "unet") + "_" + mode
            torch.manual_seed(args.seed)
            model = UNet(attention)
            start = perf_counter()
            chosen, history = fit(
                model, tensors["train"], tensors["val"], args.epochs, args.seed
            )
            write(out / f"{name}_history.csv", history)
            checkpoint = out / f"{name}.pt"
            torch.save(
                dict(
                    weights=model.state_dict(),
                    mode=mode,
                    attention=attention,
                    seed=args.seed,
                    epoch=chosen,
                    size=SIZE,
                ),
                checkpoint,
            )
            x, y = tensors["test"]
            with torch.inference_mode():
                model(x[:1])
                t = perf_counter()
                pred = (model(x) >= 0).numpy()
                ms = (perf_counter() - t) * 1000 / len(x)
            rows = [
                dict(case=n, **metrics(p[0], a[0]))
                for n, p, a in zip(parts["test"], pred, y.numpy())
            ]
            write(out / f"{name}_cases.csv", rows)
            means = {
                k: float(np.mean([r[k] for r in rows if r[k] is not None]))
                for k in list(rows[0])[1:]
                if any(r[k] is not None for r in rows)
            }
            results.append(
                dict(
                    model=name,
                    epoch=chosen,
                    val_dice=history[chosen - 1]["val_dice"],
                    **means,
                    empty=sum(r["hd95_px"] is None for r in rows),
                    batch_ms_per_image=ms,
                    bytes=checkpoint.stat().st_size,
                )
            )
            write(out / "summary.csv", results)
            print(name, means, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    main()
