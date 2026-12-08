"""Compare Phase 2 widths with photo-traced edges on the pipeline's own transects."""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry import LineString, Point, Polygon, box, shape

from mine_twin.centralia_south_validation import LEFT, RIGHT, ROWS


def main():
    root = Path("output/centralia/south-validation")
    report = json.loads((root / "phase2.json").read_text())
    route = shape(json.loads((root / "phase2_centerline.geojson").read_text())["features"][0]["geometry"])
    with rasterio.open("data/centralia/photo.tif") as source:
        grid = source.window_transform(Window(0, 8650, 1800, 1350))
    metres_per_preview_pixel = grid.a * 2.5
    reference = Polygon(list(zip(LEFT, ROWS)) + list(zip(RIGHT, ROWS))[::-1])
    reference_alignment = LineString(list(zip((np.asarray(LEFT) + RIGHT) / 2, ROWS)))
    coverage = box(0, 50, 720, 535)
    with (root / "phase2_width_validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["station_m", "photo_reference_width_m", "pipeline_width_m",
                         "signed_error_m", "comparison_status", "photo_normal_width_m",
                         "transect_angle_effect_m"])
        for section in report["cross_sections"]:
            station, estimated = section["station_m"], section["width_m"]
            delta = min(2.0, route.length - station, station) or 1.0
            before = route.interpolate(max(0, station - delta))
            after = route.interpolate(min(route.length, station + delta))
            centre = np.array(route.interpolate(station).coords[0])
            normal = np.array([before.y - after.y, after.x - before.x])
            normal /= np.linalg.norm(normal)
            ray = LineString([(~grid) * tuple(centre + distance * normal)
                              for distance in (-25, 25)])
            ray = LineString(np.array(ray.coords) / 2.5)
            part = reference.intersection(ray)
            if (part.geom_type != "LineString" or part.is_empty
                    or part.length >= ray.length - 1e-6
                    or part.boundary.intersects(ray.boundary)
                    or not coverage.contains(part)):
                writer.writerow([station, None, estimated, None, "reference_unavailable", None, None])
                continue
            width = part.length * metres_per_preview_pixel
            preview_centre = np.asarray((~grid) * tuple(centre)) / 2.5
            chainage = reference_alignment.project(Point(preview_centre))
            left_point = reference_alignment.interpolate(max(0, chainage - 12))
            right_point = reference_alignment.interpolate(min(reference_alignment.length, chainage + 12))
            photo_normal = np.array([left_point.y - right_point.y, right_point.x - left_point.x])
            photo_normal /= np.linalg.norm(photo_normal)
            photo_ray = LineString([preview_centre - 100 * photo_normal,
                                    preview_centre + 100 * photo_normal])
            photo_crossing = reference.intersection(photo_ray)
            photo_width = None
            if (photo_crossing.geom_type == "LineString" and not photo_crossing.is_empty
                    and not photo_crossing.boundary.intersects(photo_ray.boundary)
                    and coverage.contains(photo_crossing)):
                photo_width = photo_crossing.length * metres_per_preview_pixel
            difference = None if estimated is None else estimated - width
            writer.writerow([station, width, estimated, difference,
                             "pipeline_width_missing" if estimated is None else "paired",
                             photo_width, None if photo_width is None else width - photo_width])


if __name__ == "__main__":
    main()
