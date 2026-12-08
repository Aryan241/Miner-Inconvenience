"""Measure centreline coverage and extra detected length inside a reviewed area."""

import argparse
import json
from math import isfinite
from pathlib import Path

from rasterio.crs import CRS
from rasterio.warp import transform_geom
from shapely.geometry import shape
from shapely.ops import unary_union

from mine_twin.compare_haul_tracks import project_lines


def validate(candidates, reference, review_areas, metric_crs, tolerance_m):
    """Compare proximity in both directions, using only fully reviewed ground."""
    crs = CRS.from_user_input(metric_crs)
    if not crs.is_projected or crs.linear_units_factor[1] != 1:
        raise ValueError("Use a local projected CRS in metres")
    if not isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("Tolerance must be finite and positive")
    if review_areas.get("type") != "FeatureCollection" or "crs" in review_areas:
        raise ValueError("Expected a WGS84 GeoJSON FeatureCollection of reviewed polygons")
    polygons = []
    for feature in review_areas["features"]:
        geometry = shape(feature["geometry"])
        if geometry.geom_type not in {"Polygon", "MultiPolygon"} or not geometry.is_valid:
            raise ValueError("Reviewed areas must be valid polygons")
        west, south, east, north = geometry.bounds
        if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
            raise ValueError("Reviewed area coordinates must be valid longitude and latitude")
        polygons.append(shape(transform_geom("EPSG:4326", crs, feature["geometry"])))

    area = unary_union(polygons)
    if area.is_empty or not area.is_valid or not isfinite(area.area) or area.area <= 0:
        raise ValueError("Supply at least one usable reviewed area")

    predicted = unary_union(project_lines(candidates, crs)).intersection(area)
    surveyed = unary_union(project_lines(reference, crs)).intersection(area)
    # Buffer each network only after clipping it to the reviewed domain.
    found = surveyed.intersection(predicted.buffer(tolerance_m)).length if predicted.length else 0.0
    supported = predicted.intersection(surveyed.buffer(tolerance_m)).length if surveyed.length else 0.0

    return {
        "metric_crs": crs.to_string(),
        "tolerance_m": tolerance_m,
        "reviewed_area_m2": round(area.area, 2),
        "reference_m": round(surveyed.length, 2),
        "predicted_m": round(predicted.length, 2),
        "reference_found_m": round(found, 2),
        "reference_missed_m": round(surveyed.length - found, 2),
        "predicted_supported_m": round(supported, 2),
        "predicted_extra_m": round(predicted.length - supported, 2),
        "length_recall_pct": round(100 * found / surveyed.length, 2) if surveyed.length else None,
        "length_precision_pct": round(100 * supported / predicted.length, 2)
        if predicted.length else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path, help="Candidate centreline GeoJSON")
    parser.add_argument("reference", type=Path, help="All reference roads in the reviewed area")
    parser.add_argument("review_areas", type=Path, help="Reviewed area polygon GeoJSON")
    parser.add_argument("output", type=Path, help="Path for a new JSON report")
    parser.add_argument("--metric-crs", required=True)
    parser.add_argument("--tolerance-m", required=True, type=float)
    args = parser.parse_args()
    inputs = {name: getattr(args, name) for name in ("candidates", "reference", "review_areas")}
    try:
        report = validate(*(json.loads(path.read_text()) for path in inputs.values()),
                          args.metric_crs, args.tolerance_m)
        report["inputs"] = {name: str(path) for name, path in inputs.items()}
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
