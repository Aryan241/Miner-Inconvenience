"""Run the terrain-only baseline on the Centralia D_04 corridor (project root)."""
import csv
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.windows import from_bounds
from shapely.geometry import LineString

from mine_twin.pipeline_phase2 import sample_cross_sections, segment_haul_road


def main():
    source = Path("data/centralia")
    output = Path("output/centralia")
    output.mkdir(parents=True, exist_ok=True)
    # Fixed photo-interpreted alignment in EPSG:6339. Operational use is unknown.
    alignment = LineString([(512250.7, 5178816.9), (512310.7, 5178810.9),
                            (512390.7, 5178816.9), (512470.7, 5178820.9)])
    bounds = (512220.7, 5178750.9, 512500.7, 5178880.9)
    with rasterio.open(source / "terrain.tif") as terrain:
        window = from_bounds(*bounds, terrain.transform).round_offsets().round_lengths()
        dem = terrain.read(1, window=window, masked=True).filled(np.nan)
        grid = terrain.window_transform(window)
    candidates = segment_haul_road(dem, grid)
    sections = sample_cross_sections(alignment, dem, candidates, grid)
    with (output / "stations.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["station_m", "candidate_mask_width_m", "absolute_grade_pct"])
        for s in sections:
            grade = s["gradient"]
            writer.writerow([s["station_m"], s["width_m"], None if grade is None else 100*grade])
    with rasterio.open(source / "photo.tif") as photo:
        window = from_bounds(*bounds, photo.transform)
        rgb = photo.read([1, 2, 3], window=window, out_shape=(3, *dem.shape)).transpose(1, 2, 0)
    base = Image.fromarray(rgb)
    overlay = rgb.copy()
    overlay[candidates] = .55 * overlay[candidates] + .45 * np.array([255, 75, 25])
    right = Image.fromarray(overlay)
    ImageDraw.Draw(right).line([(~grid)*(x,y) for x,y in alignment.coords], fill="cyan", width=3)
    w,h=base.size
    sheet=Image.new("RGB",(2*w,h+55),"white")
    sheet.paste(base,(0,30)); sheet.paste(right,(w,30))
    pen=ImageDraw.Draw(sheet)
    pen.text((8,8),"Centralia D_04 | Aerial photograph",fill="black")
    pen.text((w+8,8),"Orange: low-slope candidates | Cyan: estimated route",fill="black")
    pen.text((8,h+34),"Source: OSMRE / Surdex / OpenTopography, Centralia Mine 2023, CC BY 4.0. Cropped and annotated.",fill="black")
    sheet.save(output / "corridor.png")


if __name__ == "__main__":
    main()
