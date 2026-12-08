"""Fit a road detector from aligned aerial images and binary road masks."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from mine_twin.image_roads import features
from mine_twin.road_benchmark import train


def train_site(images, masks):
    rng = np.random.default_rng(17)
    samples = []
    for image_path, mask_path in zip(images, masks, strict=True):
        with Image.open(image_path) as photo, Image.open(mask_path) as mask:
            if photo.size != mask.size:
                raise ValueError(f"Image and mask dimensions differ for {image_path}")
            if max(photo.size) > 1024:
                raise ValueError(f"Crop {image_path} to at most 1024 pixels per side")
            rgb = np.asarray(photo.convert("RGB"))
            target = np.asarray(mask.convert("L"))
        if not np.isin(target, [0, 1, 255]).all():
            raise ValueError(f"Expected a binary mask with values 0/1 or 0/255: {mask_path}")
        values = features(rgb).reshape(target.size, -1)
        indices = rng.choice(target.size, min(target.size, 18000), replace=False)
        samples.append((values[indices], target.ravel()[indices] > 0))
    if not samples or np.unique(np.concatenate([labels for _, labels in samples])).size != 2:
        raise ValueError("Training samples must include both road and background pixels")
    return train(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, metavar=("IMAGE", "MASK"), action="append", required=True,
                        help="Aligned training pair at the intended inference resolution. Repeat per crop.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images, masks = zip(*args.pair)
    try:
        model = train_site(images, masks)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output, compress=3)


if __name__ == "__main__":
    main()
