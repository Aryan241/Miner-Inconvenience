"""Evaluate local U-Net adaptation on five image-level Mildred holdouts."""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn.functional import binary_cross_entropy_with_logits

from mine_twin.centralia_edge_trial import corridor_images
from mine_twin.mildred_evaluation import panels
from mine_twin.unet_roads import load_model, predict_tiled, tensor


def background_crops():
    rgb, _, _ = corridor_images()
    for left in (32, 220, 820, 984):
        for top in (24, 355):
            yield rgb[top:top+128, left:left+128]
    with Image.open("data/road-benchmark/figure5.png") as figure:
        for top in (24, 434, 846, 1258, 1670):
            rgb = np.asarray(figure.crop((26, top, 420, top+394)).convert("RGB"))
            label = np.asarray(figure.crop((465, top, 859, top+394)).convert("L"))
            for y in range(0, 267, 64):
                for x in range(0, 267, 64):
                    if not (label[y:y+128, x:x+128] > 127).any():
                        yield rgb[y:y+128, x:x+128]


def adapt(model, examples, backgrounds=()):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00015)
    rng = np.random.default_rng(17)
    model.train()
    for step in range(80 if backgrounds else 64):
        _, rgb, mask = examples[(step - step//5 - 1 if backgrounds else step) % len(examples)]
        top, left = rng.integers(0, 97, size=2)
        rotation = int(rng.integers(4))
        crop = np.rot90(rgb[top:top+128, left:left+128], rotation)
        label = np.rot90(mask[top:top+128, left:left+128], rotation).copy()
        if backgrounds and step % 5 == 0:
            crop = backgrounds[int(rng.integers(len(backgrounds)))]
            label = np.zeros(crop.shape[:2], dtype=bool)
        target = torch.from_numpy(label).float()
        logits = model(tensor(crop)[None])[0, 0]
        loss = binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()


def main(extra_background=False):
    torch.manual_seed(17)
    torch.set_num_threads(4)
    examples = list(panels())
    backgrounds = tuple(background_crops()) if extra_background else ()
    suffix = "_background" if extra_background else ""
    root = Path("output/road-benchmark")
    weights = Path("output/centralia/site-calibrated/centralia_unet.pth")
    sheet = Image.new("RGB", (672, 1150), "white")
    ImageDraw.Draw(sheet).text((5, 6), "Aerial image                        Published reference                 Held-out U-Net prediction", fill="black")
    with (root / f"mildred_adapted_unet{suffix}_scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["panel", "reference_pixels", "predicted_pixels", "intersection", "union", "iou"])
        for index, (row, rgb, label) in enumerate(examples):
            model = adapt(load_model(weights), examples[:index] + examples[index+1:], backgrounds)
            pred = predict_tiled(model, rgb)
            inter = (label & pred).sum()
            union = (label | pred).sum()
            writer.writerow([row, label.sum(), pred.sum(), inter, union, inter/union if union else ""])
            for col, image in enumerate((rgb, label, pred)):
                sheet.paste(Image.fromarray(image).convert("RGB"), (224*col, 28+224*index))
    sheet.save(root / f"mildred_adapted_unet{suffix}.png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", action="store_true")
    main(parser.parse_args().background)
