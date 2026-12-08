"""Frozen-model evaluation on a separate Centralia corridor with a visible vehicle."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rasterio
from rasterio.windows import Window
import torch
from shapely.geometry import LineString, Point, Polygon

from mine_twin.road_edge_evaluation import runs

from mine_twin.unet_roads import load_model, predict_tiled

# Preview coordinates traced before inference.
ROWS = [25, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 535]
LEFT = [0, 30, 95, 151, 220, 274, 323, 363, 404, 432, 456, 471]
RIGHT = [52, 94, 160, 213, 270, 321, 368, 408, 446, 470, 492, 507]


def station_widths(candidate):
    """Compare complete cross-sections on the photo-traced reference alignment."""
    left = list(zip(LEFT, ROWS))
    right = list(zip(RIGHT, ROWS))
    polygon = Polygon(left + right[::-1])
    alignment = LineString(list(zip((np.array(LEFT) + RIGHT) / 2, ROWS)))
    metres_per_pixel = .25
    offsets = np.arange(-80, 80.25, .25)
    midpoint_index = len(offsets) // 2
    for distance in np.arange(80, alignment.length - 80, 40):
        point = np.array(alignment.interpolate(distance).coords[0])
        tangent = (np.array(alignment.interpolate(distance + 12).coords[0])
                   - np.array(alignment.interpolate(distance - 12).coords[0]))
        normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
        locations = point + offsets[:, None] * normal
        if not ((locations[:, 0] >= 0) & (locations[:, 0] < candidate.shape[1])
                & (locations[:, 1] >= 50) & (locations[:, 1] < 535)).all():
            continue
        section = polygon.intersection(LineString(locations[[0, -1]]))
        if section.geom_type != "LineString" or section.is_empty:
            continue
        columns, rows = np.floor(locations).astype(int).T
        if any(polygon.covers(Point(end)) for end in locations[[0, -1]]):
            continue
        reference_width = section.length * metres_per_pixel
        prediction = next(((lo, hi) for lo, hi in runs(candidate[rows, columns])
                           if 0 < lo <= midpoint_index < hi < len(offsets)), None)
        width = (prediction[1] - prediction[0]) * .25 * metres_per_pixel if prediction else None
        yield distance * metres_per_pixel, reference_width, width, (
            None if width is None else width - reference_width)


def main():
    torch.set_num_threads(4)
    path = Path("output/centralia/site-calibrated")
    output = Path("output/centralia/south-validation")
    output.mkdir(parents=True, exist_ok=True)
    with rasterio.open("data/centralia/photo.tif") as source:
        rgb = source.read([1, 2, 3], window=Window(0, 8650, 1800, 1350),
                          out_shape=(3, 540, 720)).transpose(1, 2, 0)
    x = np.arange(rgb.shape[1]) + .5
    y = np.arange(rgb.shape[0])[:, None] + .5
    reviewed = (y >= 50) & (y < 535)
    reference = (x >= np.interp(y, ROWS, LEFT)) & (x < np.interp(y, ROWS, RIGHT)) & reviewed
    checkpoints = {"centralia": path / "centralia_unet.pth",
                   "mixed": path / "cross-site-unet/centralia_unet.pth"}
    sheet = Image.new("RGB", (1080, 316), "white")
    draw = ImageDraw.Draw(sheet)
    sheet.paste(Image.fromarray(rgb).resize((360, 270)), (0, 24))
    draw.text((5, 5), "Southern corridor | Original", fill="black")
    with ((output / "scores.csv").open("w", newline="") as stream,
          (output / "width_comparison.csv").open("w", newline="") as width_stream):
        widths = csv.writer(width_stream)
        widths.writerow(["model", "reference_chainage_m", "photo_width_m",
                         "predicted_width_m", "signed_error_m"])
        writer = csv.writer(stream)
        writer.writerow(["model", "precision", "recall", "iou"])
        for col, (name, checkpoint) in enumerate(checkpoints.items(), start=1):
            candidate = predict_tiled(load_model(checkpoint).eval(), rgb) & reviewed
            widths.writerows((name, *row) for row in station_widths(candidate))
            inside = candidate & reference
            hits = np.count_nonzero(inside)
            writer.writerow([name, hits / max(1, candidate.sum()), hits / reference.sum(),
                             hits / (candidate | reference).sum()])
            overlay = rgb.copy()
            overlay[inside] = (35, 181, 107)
            overlay[candidate & ~reference] = (235, 91, 55)
            overlay[reference & ~candidate] = (255, 211, 65)
            sheet.paste(Image.fromarray(overlay).resize((360, 270)), (360*col, 24))
            draw.text((360*col+5, 5), f"{name.title()} checkpoint", fill="black")
    draw.text((5, 300), "Green: overlap | Orange: extra | Yellow: missed. OSMRE / Surdex / OpenTopography, Centralia Mine 2023, CC BY 4.0.", fill="black")
    sheet.save(output / "comparison.png")


if __name__ == "__main__":
    main()
