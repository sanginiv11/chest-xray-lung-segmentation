"""Prepare a fixed 40-case external sample from the public Shenzhen collection."""

import random
import re
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("data/shenzhen")
BASE = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Shenzhen-Hospital-CXR-Set/CXR_png/"
MASKS = "https://www.kaggle.com/api/v1/datasets/download/yoctoman/shcxr-lung-mask"


def fetch(url, dest):
    if dest.exists():
        return
    tmp = dest.with_suffix(".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "90", url, "-o", str(tmp)],
        check=True,
    )
    tmp.replace(dest)


if __name__ == "__main__":
    for folder in ("images", "masks"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    archive = ROOT / "masks.zip"
    fetch(MASKS, archive)
    rng = random.Random(42)
    with zipfile.ZipFile(archive) as z:
        names = sorted(
            n
            for n in z.namelist()
            if re.fullmatch(r"mask/CHNCXR_\d{4}_[01]_mask\.png", n)
        )
        chosen = []
        for label in (0, 1):
            chosen.extend(
                rng.sample([n for n in names if n.endswith(f"_{label}_mask.png")], 20)
            )
        files = []
        for n in chosen:
            name = Path(n).name.replace("_mask.png", ".png")
            files.append(name)
            (ROOT / "masks" / name).write_bytes(z.read(n))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: fetch(BASE + n, ROOT / "images" / n), files))
