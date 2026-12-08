"""Evaluate site-trained road detection on a withheld Centralia corridor section."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rasterio
from scipy.ndimage import rotate
from rasterio.windows import from_bounds

from mine_twin.image_roads import features, predict_mask
from mine_twin.road_benchmark import train
from mine_twin.road_edge_evaluation import runs

# Visually traced edges of the travelled strip at 25 cm/pixel.
# The corridor's operational use and the surface-width convention are unknown.
STATIONS = [0, 80, 160, 240, 320, 400, 480, 560, 640, 720, 800,
            880, 960, 1040, 1119]
UPPER = [225, 228, 233, 237, 249, 256, 252, 243, 234, 224, 217,
         210, 206, 200, 194]
LOWER = [242, 246, 250, 257, 270, 275, 271, 262, 254, 246, 239,
         231, 224, 218, 213]


def corridor_images():
    bounds = (512220.7, 5178750.9, 512500.7, 5178880.9)
    with rasterio.open("data/centralia/photo.tif") as source:
        rgb = source.read([1, 2, 3], window=from_bounds(*bounds, source.transform),
                          out_shape=(3, 520, 1120)).transpose(1, 2, 0)
    x = np.arange(rgb.shape[1])
    y = np.arange(rgb.shape[0])[:, None]
    upper = np.interp(x, STATIONS, UPPER)
    lower = np.interp(x, STATIONS, LOWER)
    reference = (y >= upper) & (y < lower)
    return rgb, reference, bounds


def fit_corridor(augment=False):
    rgb, reference, bounds = corridor_images()
    rng = np.random.default_rng(17)
    samples = []
    for limits in (slice(0, 300), slice(820, 1120)):
        crop = rgb[:, limits]
        mask = reference[:, limits]
        angles = (0, 30, 60, 90, 120, 150) if augment else (0,)
        for angle in angles:
            image = rotate(crop, angle, order=1) if angle else crop
            labels = rotate(mask, angle, order=0) if angle else mask
            valid = rotate(np.ones_like(mask), angle, order=0) if angle else np.ones_like(mask)
            values = features(image).reshape(labels.size, -1)
            indices = rng.choice(np.flatnonzero(valid), 7000 if augment else 25000, replace=False)
            samples.append((values[indices], labels.ravel()[indices]))
    return rgb, reference, train(samples), bounds


def main():
    rgb, reference, model, bounds = fit_corridor()
    # 20 m guard bands keep evaluation stations away from the training areas.
    middle = slice(380, 740)
    prediction = predict_mask(model, rgb[:, middle])
    target = reference[:, middle]
    overlap = (prediction & target).sum() / (prediction | target).sum()
    print(f"Road-class IoU on withheld middle section: {overlap:.3f}")
    output = Path("output/centralia/site-calibrated")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "edges.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["easting_m", "reference_span_m", "predicted_span_m", "absolute_error_m",
                         "north_edge_offset_m", "south_edge_offset_m"])
        for column in range(20, prediction.shape[1]-20, 20):
            a, b = runs(target[:, column])[0]
            midpoint = (a+b)//2
            pair = next(((p, q) for p, q in runs(prediction[:, column])
                         if p <= midpoint < q and 0 < p and q < target.shape[0]), None)
            width = (pair[1]-pair[0]) if pair else None
            writer.writerow([bounds[0]+(middle.start+column+.5)*.25, (b-a)*.25,
                             None if width is None else width*.25,
                             None if width is None else abs(width-(b-a))*.25,
                             None if pair is None else (a-pair[0])*.25,
                             None if pair is None else (b-pair[1])*.25])
    overlay = rgb[:, middle].copy()
    overlay[prediction & target] = (35, 181, 107)
    overlay[prediction & ~target] = (235, 91, 55)
    overlay[target & ~prediction] = (255, 211, 65)
    h, w = prediction.shape
    image = Image.new("RGB", (2*w, h+44), "white")
    image.paste(Image.fromarray(rgb[:, middle]), (0, 22))
    image.paste(Image.fromarray(overlay), (w, 22))
    draw = ImageDraw.Draw(image)
    draw.text((5, 5), "Withheld corridor | Original aerial image", fill="black")
    draw.text((w+5, 5), "Green = overlap, orange = extra, yellow = missed", fill="black")
    draw.text((5, h+27), "Centralia Mine 2023 | OSMRE / Surdex / OpenTopography | CC BY 4.0", fill="black")
    image.save(output / "overlay.png")


if __name__ == "__main__":
    main()
