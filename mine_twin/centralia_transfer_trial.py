"""Test the Centralia detector on a separate curved mine-site corridor."""
from pathlib import Path

import csv
import numpy as np
from PIL import Image, ImageDraw
import rasterio
from rasterio.windows import Window

from mine_twin.centralia_edge_trial import fit_corridor
from mine_twin.image_roads import features, predict_mask
from mine_twin.road_benchmark import train

# Image-traced edges in a 50 cm preview, recorded before running the detector.
ROWS = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 590]
LEFT = [460, 404, 336, 270, 217, 183, 154, 134, 124, 112, 102, 82, 51]
RIGHT = [505, 448, 379, 304, 254, 214, 180, 158, 148, 141, 132, 106, 84]


def main(calibrate=False, augment=False, multiscale=False):
    with rasterio.open("data/centralia/photo.tif") as source:
        rgb = source.read([1, 2, 3], window=Window(4400, 2300, 3400, 3300),
                          out_shape=(3, 1320, 1360)).transpose(1, 2, 0)
    x = np.arange(rgb.shape[1]) / 2
    y = np.arange(rgb.shape[0])[:, None] / 2
    valid = (y >= 25) & (y < 580)
    reference = (x >= np.interp(y, ROWS, LEFT)) & (x < np.interp(y, ROWS, RIGHT))
    output = Path("output/centralia/site-calibrated")
    output.mkdir(parents=True, exist_ok=True)
    if multiscale:
        _, _, model, _ = fit_corridor()
        photo = Image.fromarray(rgb)
        with (output / "transfer_scales.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["scale", "iou", "precision", "recall"])
            for scale in (1, .75, .5, .375, .25):
                size = tuple(round(n * scale) for n in photo.size)
                reduced = np.asarray(photo.resize(size, Image.Resampling.BILINEAR))
                mask = predict_mask(model, reduced)
                full_mask = np.asarray(Image.fromarray(mask).resize(photo.size, Image.Resampling.NEAREST))
                true = (reference & full_mask & valid).sum()
                union = ((reference | full_mask) & valid).sum()
                writer.writerow([scale, true / union, true / max(1, (full_mask & valid).sum()),
                                 true / (reference & valid).sum()])
        return
    if calibrate:
        rng = np.random.default_rng(17)
        samples = []
        for rows in (slice(50, 400), slice(860, 1160)):
            labels = reference[rows].ravel()
            values = features(rgb[rows]).reshape(labels.size, -1)
            indices = rng.choice(labels.size, 40000, replace=False)
            samples.append((values[indices], labels[indices]))
        valid = (y >= 230) & (y < 400)
        pred = np.zeros_like(reference)
        pred[460:800] = predict_mask(train(samples), rgb[460:800])
    else:
        _, _, model, _ = fit_corridor(augment=augment)
        pred = predict_mask(model, rgb)
    true = (reference & pred & valid).sum()
    union = ((reference | pred) & valid).sum()
    print(f"IoU={true/union:.3f}, precision={true/max(1,(pred & valid).sum()):.3f}, "
          f"recall={true/(reference & valid).sum():.3f}")
    summary = rgb.copy()
    summary[reference & pred & valid] = (35, 181, 107)
    summary[pred & ~reference & valid] = (235, 91, 55)
    summary[reference & ~pred & valid] = (255, 211, 65)
    sheet = Image.new("RGB", (1360, 704), "white")
    for i, values in enumerate((rgb, summary)):
        sheet.paste(Image.fromarray(values).resize((680, 660)), (i*680, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((6, 5), "Separate corridor | Original imagery", fill="black")
    draw.text((686, 5), "Green: overlap | Orange: extra | Yellow: missed", fill="black")
    draw.text((6, 687), "Centralia Mine 2023 | OSMRE / Surdex / OpenTopography | CC BY 4.0", fill="black")
    name = "curved_holdout.png" if calibrate else "transfer.png"
    if augment:
        name = "transfer_rotations.png"
    sheet.save(output / name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--augment", action="store_true")
    mode.add_argument("--multiscale", action="store_true")
    args = parser.parse_args()
    main(args.calibrate, args.augment, args.multiscale)
