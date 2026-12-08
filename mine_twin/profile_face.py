"""Measure a terrain section between reviewer-marked toe and crest points."""

import argparse
import csv
import json
from math import ceil, isfinite
from pathlib import Path

import numpy as np
import rasterio
from shapely.geometry import LineString

from mine_twin.compare_haul_tracks import project_lines


def measure(dem_path, transect_path, spacing):
    if not isfinite(spacing) or spacing <= 0:
        raise ValueError("Use a positive, finite spacing")
    with rasterio.open(dem_path) as dem:
        if not dem.crs or not dem.crs.is_projected or dem.crs.linear_units_factor[1] != 1:
            raise ValueError("Use a projected DEM with metre units")
        lines = project_lines(json.loads(transect_path.read_text()), dem.crs)
        if len(lines) != 1 or not isinstance(lines[0], LineString) or len(lines[0].coords) != 2:
            raise ValueError("Provide a single straight LineString from toe to crest")
        line = lines[0]
        grid = dem.transform
        pixel_spacing = np.linalg.svd([[grid.a, grid.b], [grid.d, grid.e]],
                                      compute_uv=False)[-1]
        if not isfinite(pixel_spacing) or pixel_spacing <= 0:
            raise ValueError("The DEM grid must have finite, positive spacing")
        # Inspect coverage at subpixel spacing even if output stations are farther apart.
        intervals = ceil(line.length / min(spacing, pixel_spacing / 2))
        if intervals > 1_000_000:
            raise ValueError("Use a shorter section or larger station spacing")
        distances = np.linspace(0, line.length, intervals + 1)
        points = [line.interpolate(distance).coords[0][:2] for distance in distances]
        elevations = []
        for point, value in zip(points, dem.sample(points, masked=True), strict=True):
            row, col = dem.index(*point)
            if not (0 <= row < dem.height and 0 <= col < dem.width):
                elevations.append(None)
            else:
                height = value[0]
                elevations.append(None if np.ma.is_masked(height) or not np.isfinite(height)
                                  else float(height))
        crs = dem.crs.to_string()
    coverage = sum(height is not None for height in elevations) / len(elevations)
    rise = elevations[-1] - elevations[0] if coverage == 1 else None
    report = {
        "source_dem": str(dem_path),
        "source_transect": str(transect_path),
        "horizontal_crs": crs,
        "analysis_type": "reviewer_marked_geometry_screening",
        "horizontal_run_m": round(line.length, 3),
        "coverage_fraction": coverage,
        "rise_m": round(rise, 3) if rise is not None else None,
        "toe_to_crest_angle_deg": round(float(np.degrees(np.arctan2(rise, line.length))), 2)
        if rise is not None else None,
    }
    return report, zip(distances, points, elevations, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", type=Path)
    parser.add_argument("transect", type=Path, help="WGS84 GeoJSON toe-to-crest line")
    parser.add_argument("directory", type=Path, help="New output directory")
    parser.add_argument("--spacing-m", type=float, default=1)
    args = parser.parse_args()
    try:
        report, rows = measure(args.dem, args.transect, args.spacing_m)
        args.directory.mkdir()
        with (args.directory / "profile.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["distance_m", "easting_m", "northing_m", "elevation_m"])
            writer.writerows((round(distance, 3), *point, height) for distance, point, height in rows)
        (args.directory / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
