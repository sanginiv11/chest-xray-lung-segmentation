"""Load local study checkpoints and generate a binary mask."""

from time import perf_counter

import torch

from .data import SIZE, preprocess
from .model import UNet


@torch.inference_mode()
def predict(path, image):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["size"] != SIZE:
        raise ValueError("Incompatible input size")
    model = UNet(checkpoint["attention"])
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    x = preprocess(image, checkpoint["mode"])
    start = perf_counter()
    mask = (model(x[None])[0, 0] >= 0).numpy()
    return x[0].numpy(), mask, (perf_counter() - start) * 1000
