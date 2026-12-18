"""Download only the public Montgomery images and paired lung masks."""

import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/"
FOLDERS = ("CXR_png", "ManualMask/leftMask", "ManualMask/rightMask")


def download(path):
    target = Path("data") / path
    if target.exists():
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_suffix(".part")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "90",
            BASE + path,
            "-o",
            str(temp),
        ],
        check=True,
    )
    if not temp.read_bytes().startswith(b"\x89PNG"):
        raise ValueError(path)
    temp.replace(target)


if __name__ == "__main__":
    index = subprocess.check_output(
        ["curl", "-fsSL", BASE + "CXR_png/index.html"], text=True
    )
    names = sorted(set(re.findall(r"MCUCXR_\d+_[01]\.png", index)))
    if len(names) != 138:
        raise ValueError(f"Expected 138 images, found {len(names)}")
    with ThreadPoolExecutor(5) as pool:
        jobs = [pool.submit(download, f"{d}/{n}") for n in names for d in FOLDERS]
        for job in jobs:
            job.result()
