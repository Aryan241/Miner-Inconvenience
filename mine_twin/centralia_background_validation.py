"""Compare baseline and two-pass candidate extraction on Centralia control crops."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from affine import Affine
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from rasterio.windows import Window, bounds
from scipy.ndimage import gaussian_filter
from shapely.geometry import box, mapping
import torch

from mine_twin.image_roads import dark_road_mask, predict_survey_crop
from mine_twin.pipeline_phase2 import candidate_keep_indices, extract_candidate_centerlines
from mine_twin.validate_road_candidates import validate


def main():
    torch.set_num_threads(4)
    output = Path("output/centralia")
    cases = [("Water", 30, 30), ("Bare ground", 565, 224),
             ("Vegetation", 660, 385), ("Visible bend", 330, 275)]
    sheet = Image.new("RGB", (720, 4 * 263), "white")
    benchmark = []
    contrast_metrics = []
    with (rasterio.open("data/centralia/photo.tif") as photo,
          (output / "refined_background_controls.csv").open("w", newline="") as stream):
        writer = csv.writer(stream)
        writer.writerow(["scene", "baseline_candidates", "baseline_total_m",
                         "refined_candidates", "refined_total_m"])
        for index, (name, x, y) in enumerate(cases):
            window = Window(round(12.5*x), round(12.5*y), 1500, 1500)
            grid = photo.window_transform(window) * Affine.scale(3)
            settings = dict(crs=photo.crs, transform=grid, width=500, height=500)
            with MemoryFile() as memory, memory.open(driver="GTiff", count=1, dtype="float32",
                                                        **settings) as target:
                scores = [
                    predict_survey_crop(checkpoint, photo.name, target, road_score=True)
                    for checkpoint in (output / "site-calibrated/centralia_unet.pth",
                                       output / "dark_road_adapted.pth")
                ]
                raw = (scores[0] + scores[1]) / 2 >= .5
                contrast = dark_road_mask(photo.name, target, raw)
            valid = np.isfinite(scores[0]) & np.isfinite(scores[1])
            mean = np.where(valid, (scores[0] + scores[1]) / 2, 0)
            sigma = 4 / abs(grid.a)
            smoothed = gaussian_filter(mean, sigma)
            weights = gaussian_filter(valid.astype(np.float32), sigma)
            baseline = list(extract_candidate_centerlines(scores[0] >= .5, grid))
            candidates = sorted(
                [line for mask in (mean >= .5, valid & (smoothed >= .5 * weights))
                 for line in extract_candidate_centerlines(mask, grid)],
                key=lambda line: line.length, reverse=True,
            )
            refined = [candidates[i] for i in candidate_keep_indices(candidates, 2)]
            contrast_lines = list(extract_candidate_centerlines(contrast, grid))
            with_contrast = sorted(candidates + contrast_lines, key=lambda line: line.length,
                                   reverse=True)
            combined = [with_contrast[i] for i in candidate_keep_indices(with_contrast, 2)]
            writer.writerow([name, len(baseline), round(sum(line.length for line in baseline), 2),
                             len(refined), round(sum(line.length for line in refined), 2)])
            if name != "Visible bend":
                def collection(geometries):
                    return {"type": "FeatureCollection", "features": [
                        {"type": "Feature", "geometry": transform_geom(
                            photo.crs, "EPSG:4326", mapping(geometry))}
                        for geometry in geometries
                    ]}

                area = collection([box(*bounds(window, photo.transform))])
                for method, lines in (("baseline", baseline), ("refined", refined),
                                      ("contrast_only", contrast_lines), ("combined", combined)):
                    metrics = validate(collection(lines), collection([]), area, photo.crs, 5)
                    row = {"scene": name, "method": method, **metrics}
                    if method in {"baseline", "refined"}:
                        benchmark.append(row)
                    if method != "baseline":
                        contrast_metrics.append(row)
            with WarpedVRT(photo, **settings, resampling=Resampling.bilinear) as aligned:
                rgb = aligned.read([1, 2, 3]).transpose(1, 2, 0)
            for col, (label, lines) in enumerate((("Original", baseline), ("Refined", refined))):
                image = Image.fromarray(rgb)
                draw = ImageDraw.Draw(image)
                for line in lines:
                    draw.line([(~grid) * point for point in line.coords], fill="#5cffff", width=5)
                y0 = index * 263
                sheet.paste(image.resize((350, 240)), (col * 360, y0 + 20))
                ImageDraw.Draw(sheet).text((col*360+4, y0+3), f"{name} | {label}", fill="black")
    sheet.save(output / "refined_background_controls.png")
    (output / "background_metric_benchmark.json").write_text(
        json.dumps(benchmark, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "dark_contrast_background_benchmark.json").write_text(
        json.dumps(contrast_metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
