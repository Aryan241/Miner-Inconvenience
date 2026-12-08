"""Demonstrate Phase 2 measurements on photo-drawn road edges at Centralia."""

import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
import rasterio
from rasterio.windows import Window
from shapely.geometry import LineString, Polygon, mapping
from shapely.ops import substring

from mine_twin.centralia_south_validation import LEFT, RIGHT, ROWS


def main():
    output = Path("output/centralia/reviewed-measurements")
    output.mkdir(parents=True, exist_ok=True)
    dem = Path("data/centralia/south_dem.tif")
    photo_window = Window(0, 8650, 1800, 1350)
    with rasterio.open("data/centralia/photo.tif") as photo:
        grid = photo.window_transform(photo_window)
        crs = photo.crs
        rgb = photo.read([1, 2, 3], window=photo_window,
                         out_shape=(3, 540, 720)).transpose(1, 2, 0)
    with rasterio.open(dem) as surface:
        if surface.crs != crs:
            raise ValueError("The demo expects matching survey and image coordinate references")

    def projected(columns, rows):
        return [grid * (x * 2.5, y * 2.5) for x, y in zip(columns, rows, strict=True)]

    left, right = projected(LEFT, ROWS), projected(RIGHT, ROWS)
    road = Polygon(left + right[::-1])
    centreline = LineString(projected((np.asarray(LEFT) + RIGHT) / 2, ROWS))
    # Start and end inside the traced corridor so cross-sections can reach both sides.
    centreline = substring(centreline, 12, centreline.length - 12)
    for name, geometry in (("photo_road", road), ("photo_alignment", centreline)):
        native = {"type": "Feature", "geometry": mapping(geometry), "properties": {}}
        (output / f"{name}.projected.json").write_text(json.dumps(native) + "\n")

    subprocess.run([
        sys.executable, "-m", "mine_twin.pipeline_phase2",
        "--dem", str(dem), "--road_polygons", str(output / "photo_road.projected.json"),
        "--road_centerline", str(output / "photo_alignment.projected.json"),
        "--road_mask_out", str(output / "road_mask.tif"),
        "--centerline_out", str(output / "alignment.projected.json"),
        "--output", str(output / "screening.json"), "--config", "config/demo_rules.yaml",
    ], check=True)
    report = json.loads((output / "screening.json").read_text())
    if report["num_flagged"] or report["num_compliant"]:
        raise ValueError("The demo must report indeterminate rule outcomes")

    panel = Image.fromarray(rgb)
    draw = ImageDraw.Draw(panel)

    def on_photo(coordinates):
        return [tuple(np.asarray((~grid) * tuple(point)) / 2.5) for point in coordinates]

    for edge in (left, right):
        draw.line(on_photo(edge), fill="#ffe350", width=2)
    draw.line(on_photo(centreline.coords), fill="#47dfff", width=2)
    with (output / "measurements.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["station_m", "raster_width_m", "photo_polygon_width_m",
                         "difference_m", "grade_start_m", "absolute_grade_pct"])
        for row in report["cross_sections"]:
            station = row["station_m"]
            delta = min(2, station, centreline.length - station) or 1
            before = centreline.interpolate(max(0, station - delta))
            after = centreline.interpolate(min(centreline.length, station + delta))
            centre = np.asarray(centreline.interpolate(station).coords[0])
            normal = np.asarray([before.y - after.y, after.x - before.x])
            normal /= np.linalg.norm(normal)
            section = road.intersection(LineString([centre - 25 * normal, centre + 25 * normal]))
            width = row["width_m"]
            photo_width = section.length if section.geom_type == "LineString" else None
            difference = width - photo_width if width is not None and photo_width else None
            grade = row["gradient"]
            if photo_width:
                draw.line(on_photo(section.coords), fill="#fff7e5", width=2)
            writer.writerow([station, width, round(photo_width, 2) if photo_width else None,
                             round(difference, 2) if difference is not None else None,
                             row["grade_start_m"], round(100 * grade, 2) if grade is not None else None])
    panel.save(output / "measurements.png")


if __name__ == "__main__":
    main()
