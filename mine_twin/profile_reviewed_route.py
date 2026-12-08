"""Sample a preliminary terrain profile along a photo-reviewed route candidate."""

import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import numpy as np
import rasterio

from mine_twin.compare_haul_tracks import project_lines
from mine_twin.pipeline_phase2 import sample_cross_sections


def profile(candidates, decisions, dem, output, rank, interval_m):
    if not isfinite(interval_m) or interval_m <= 0:
        raise ValueError("The station interval must be finite and positive")
    candidate_bytes = candidates.read_bytes()
    layer_id = sha256(candidate_bytes).hexdigest()
    collection = json.loads(candidate_bytes)
    matches = [feature for feature in collection["features"]
               if feature["properties"]["length_rank"] == rank]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one candidate with route ID {rank}")

    if decisions is None:
        if matches[0]["properties"].get("status") != "reviewer_guided_candidate":
            raise ValueError("Manual photo review applies to a reviewer-guided candidate")
    else:
        with decisions.open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if row.get("length_rank") == str(rank)]
        if (len(rows) != 1 or rows[0].get("layer_id") != layer_id
                or rows[0].get("photo_review") != "visible_road"):
            raise ValueError("Select a route marked Follows a visible road in this layer's review CSV")

    with rasterio.open(dem) as dataset:
        crs = dataset.crs
        if not crs or not crs.is_projected or crs.linear_units_factor[1] != 1:
            raise ValueError("Use a DEM with a projected metre CRS and elevations in metres")
        line, = project_lines({**collection, "features": matches}, crs)
        heights = dataset.read(1, masked=True).astype(np.float64).filled(np.nan)
        samples = sample_cross_sections(
            line, heights, np.isfinite(heights), dataset.transform,
            interval_m=interval_m, cross_width_m=0,
        )
    if not any(sample["gradient"] is not None for sample in samples):
        raise ValueError("No complete grade intervals. Check the DEM coverage and station spacing.")

    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["layer_id", "route_id", "source_dem", "horizontal_crs", "station_m",
                         "easting_m", "northing_m", "elevation_m", "grade_start_m",
                         "absolute_grade_pct", "status", "photo_review_source"])
        for row in samples:
            grade = row["gradient"]
            writer.writerow([layer_id, rank, dem, crs.to_string(), row["station_m"],
                             *row["center_xy"], row["center_elev"], row["grade_start_m"],
                             round(grade * 100, 2) if grade is not None else None,
                             "terrain_screening" if grade is not None else "grade_unavailable",
                             "manual_confirmation" if decisions is None else "review_csv"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="WGS84 candidate GeoJSON")
    parser.add_argument("decisions", type=Path, nargs="?", help="CSV exported from the review map")
    parser.add_argument("dem", type=Path, help="Projected elevation raster with heights in metres")
    parser.add_argument("output", type=Path, help="Path for a new profile CSV")
    parser.add_argument("--rank", type=int, required=True, help="Route number shown in the review map")
    parser.add_argument("--interval-m", type=float, default=10)
    parser.add_argument("--confirm-photo-review", action="store_true",
                        help="Confirm a reviewer-guided line was checked against the imagery")
    args = parser.parse_args()
    if (args.decisions is None) != args.confirm_photo_review:
        parser.error("Supply a decisions CSV or use --confirm-photo-review for a guided candidate")
    try:
        profile(args.candidates, args.decisions, args.dem, args.output, args.rank, args.interval_m)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
