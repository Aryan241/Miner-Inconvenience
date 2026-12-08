"""Load and run the released four-level aerial U-Net."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import torch


def load_model(weights=None):
    root = Path("data/road-models")
    checkpoint = root / "uavid-unet.pth"
    expected = "32fd1735b805f27bf31048f14a276ff3c3d5cba78b7ca2f63c6d49ea6dea1468"
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Wrong aerial checkpoint checksum")
    spec = importlib.util.spec_from_file_location("unet_model", root / "unet_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.UNet()
    state = torch.load(weights or checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state if weights else state["model_state_dict"])
    return model


def tensor(rgb):
    return torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float() / 255


def predict_tiled_logits(model, rgb, *, border=32):
    # Keep only the centre of each overlapping tile to avoid stitching artefacts.
    if border < 0 or border % 8:
        raise ValueError("Tile border must be a nonnegative multiple of eight pixels")
    tile_size = 192 + 2 * border
    padded = np.pad(rgb, ((border, 192+border), (border, 192+border), (0, 0)), mode="reflect")
    prediction = np.zeros(rgb.shape[:2], dtype=np.float32)
    with torch.inference_mode():
        for y in range(0, rgb.shape[0], 192):
            for x in range(0, rgb.shape[1], 192):
                tile = padded[y:y+tile_size, x:x+tile_size]
                height, width = prediction[y:y+192, x:x+192].shape
                logits = model(tensor(tile)[None])[0, 0]
                prediction[y:y+192, x:x+192] = logits[border:border+height, border:border+width].numpy()
    return prediction


def predict_shifted_logits(model, rgb, offset):
    """Move the inference seams without shifting the resulting map."""
    if not 0 <= offset < 192:
        raise ValueError("Tile offset must be between 0 and 191 pixels")
    if offset == 0:
        return predict_tiled_logits(model, rgb)
    padded = np.pad(rgb, ((offset, 0), (offset, 0), (0, 0)), mode="reflect")
    return predict_tiled_logits(model, padded)[offset:, offset:]


def predict_tiled(model, rgb):
    return predict_tiled_logits(model, rgb) >= 0
