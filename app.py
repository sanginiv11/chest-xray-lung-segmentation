"""Local research viewer. Launch with streamlit run app.py."""

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError



st.set_page_config(page_title="Montgomery lung masks", layout="wide")
st.title("Lung segmentation explorer")
st.caption(
    "Research demonstration only. Use de-identified images. Never use these masks for diagnosis or care."
)
view = st.radio(
    "Explore the model", ["Study results", "Upload an X-ray"], horizontal=True
)
if view == "Study results":
    st.subheader("Attention U-Net on chest X-rays")
    st.write(
        "These saved results show how closely the predicted lung regions matched "
        "the reference masks. A Dice score of 1 means perfect overlap."
    )
    left, right = st.columns(2)
    left.metric("Montgomery · 21 test images · mean Dice", "0.945")
    right.metric("Shenzhen · 40 external images · mean Dice", "0.868")
    st.caption("The same model was tested on Shenzhen images without retraining.")
    st.image(
        str(Path(__file__).resolve().parent / "reports/study/errors.png"),
        caption="Montgomery test set · Median Dice case above and lowest Dice case below. "
        "Teal shows overlap, orange shows extra predictions and purple shows missed regions.",
        width="stretch",
    )
    st.markdown("[View the full study](https://github.com/sanginiv11/chest-xray-lung-segmentation#preprocessing-experiment)")
    st.stop()

st.caption("Uploads are processed on the server. Use only de-identified images.")
paths = sorted(Path("reports/study").glob("*.pt")) + sorted(Path("runs").glob("*/*.pt"))
if not paths:
    st.info(
        "Run python -m lung.download and python -m lung.train from the repository root first."
    )
    st.stop()

selected = st.multiselect(
    "Compare checkpoints", paths, default=paths[:1], format_func=str
)
upload = st.file_uploader(
    "Frontal chest radiograph · 8-bit PNG or JPEG", type=["png", "jpg", "jpeg"]
)
if upload is None:
    st.stop()
try:
    with Image.open(upload) as source:
        if source.width * source.height > 25_000_000 or source.mode not in (
            "L",
            "RGB",
            "RGBA",
        ):
            st.error("Use an 8-bit grayscale or RGB image up to 25 megapixels.")
            st.stop()
        image = np.asarray(source.convert("L"))
except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
    st.error("Unable to open the uploaded image.")
    st.stop()

import torch
from lung.inference import predict

torch.set_num_threads(2)
for path in selected:
    x, mask, elapsed = predict(path, image)
    st.subheader(path.stem.replace("_", " ").title())
    st.caption(f"96 × 96 model grid · {elapsed:.1f} ms forward pass on CPU")
    overlay = Image.new("RGB", (mask.shape[1], mask.shape[0]), (21, 198, 182))
    gray = Image.fromarray(image).resize(overlay.size).convert("RGB")
    blend = Image.blend(gray, overlay, 0.45)
    marked = Image.composite(blend, gray, Image.fromarray(mask))
    for col, data, label in zip(
        st.columns(4),
        [image, x, mask.astype(np.uint8) * 255, marked],
        ["Original", "Model input", "Binary mask", "Overlay"],
    ):
        col.image(data, caption=label, width="stretch")
