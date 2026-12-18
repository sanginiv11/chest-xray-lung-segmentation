"""Generate the README example from a local MontgomerySet folder."""
import sys
from pathlib import Path

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import wiener


def read(folder):
    path = Path(sys.argv[1]) / folder / "MCUCXR_0001_0.png"
    image = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return cv.resize(image, (1223, 1005), interpolation=cv.INTER_AREA)


def components(mask, minimum, limit=None):
    _, ids, stats, _ = cv.connectedComponentsWithStats(mask)
    sizes = stats[1:, cv.CC_STAT_AREA]
    keep = np.argsort(-sizes)[:limit]
    return np.isin(ids, 1 + keep[sizes[keep] >= minimum]).astype(np.uint8)


def disk(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


def segment(image):
    enhanced = cv.createCLAHE(clipLimit=2.56).apply(image)
    # Constant patches can produce intermediate divisions by zero in SciPy.
    with np.errstate(divide="ignore", invalid="ignore"):
        filtered = wiener(enhanced.astype(float), (5, 5))
    if not np.isfinite(filtered).all():
        raise ValueError("Non-finite Wiener output")
    scaled = cv.normalize(filtered, None, 0, 255, cv.NORM_MINMAX, cv.CV_8U)
    h, w = image.shape
    region = np.s_[round(.08*h):round(.92*h), round(.12*w):round(.88*w)]
    mask = np.zeros_like(image)
    _, mask[region] = cv.threshold(scaled[region], 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)
    mask = components(mask, .01 * image.size)
    closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, disk(7))
    flood = closed.copy()
    cv.floodFill(flood, None, (0, 0), 1)
    filled = components(closed | (1 - flood), 1, 2)
    opened = cv.morphologyEx(filled, cv.MORPH_OPEN, disk(3))
    return cv.morphologyEx(opened, cv.MORPH_CLOSE, disk(3))


if __name__ == "__main__":
    xray = read("CXR_png")
    reference = (read("ManualMask/leftMask") | read("ManualMask/rightMask")) > 127
    predicted = segment(xray)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for ax, data, title in zip(axes, [xray, predicted, reference],
                               ["Chest X-ray", "Python segmentation", "Reference mask"]):
        ax.imshow(data, cmap="gray")
        ax.set_title(title, color="#152e44", weight="bold")
        ax.axis("off")
    output = Path(__file__).resolve().parents[1] / "reports/figures/montgomery.png"
    fig.savefig(output, dpi=150)
