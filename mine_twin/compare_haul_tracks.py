"""Attach spatial overlap with mine-supplied haul-truck tracks to road candidates."""

import argparse
import json
from math import isfinite
from pathlib import Path

from rasterio.crs import CRS
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape
from shapely.ops import unary_union


def project_lines(collection, metric_crs):
    if collection.get("type") != "FeatureCollection" or "crs" in collection:
        raise ValueError("Expected a WGS84 longitude/latitude GeoJSON FeatureCollection")
    lines = []
    for feature in collection["features"]:
        geometry = shape(feature["geometry"])
        if geometry.geom_type not in {"LineString", "MultiLineString"} or geometry.is_empty:
            raise ValueError("Expected nonempty track or candidate lines")
        west, south, east, north = geometry.bounds
        if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
            raise ValueError("GeoJSON coordinates must be valid longitude and latitude")
        line = shape(transform_geom("EPSG:4326", metric_crs, mapping(geometry)))
        if not line.is_valid or not isfinite(line.length) or line.length <= 0:
            raise ValueError("Expected a valid line with positive projected length")
        lines.append(line)
    return lines


def compare(candidates, tracks, metric_crs, distance_m):
    """Measure candidate length within tolerance of a supplied truck track."""
    crs = CRS.from_user_input(metric_crs)
    if not crs.is_projected or crs.linear_units_factor[1] != 1:
        raise ValueError("Use a local projected CRS with metre units")
    if not isfinite(distance_m) or distance_m <= 0:
        raise ValueError("Track tolerance must be finite and positive")
    lines = project_lines(candidates, crs)
    track_lines = project_lines(tracks, crs)
    if not track_lines:
        raise ValueError("Supply at least one haul-truck track for comparison")
    support = unary_union([track.buffer(distance_m) for track in track_lines])
    features = []
    for feature, line in zip(candidates["features"], lines, strict=True):
        overlap = line.intersection(support).length
        properties = dict(feature.get("properties") or {})
        properties.update({
            "track_overlap_m": round(overlap, 2),
            "track_overlap_pct": round(100 * overlap / line.length, 2),
            "track_tolerance_m": distance_m,
        })
        features.append({**feature, "properties": properties})
    return {**candidates, "features": features}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("haul_tracks", type=Path, help="WGS84 lines from known haul trucks")
    parser.add_argument("output", type=Path)
    parser.add_argument("--metric-crs", required=True)
    parser.add_argument("--distance-m", required=True, type=float)
    args = parser.parse_args()
    if args.output.resolve() in {args.candidates.resolve(), args.haul_tracks.resolve()}:
        parser.error("Choose a separate output path")
    try:
        result = compare(json.loads(args.candidates.read_text()),
                         json.loads(args.haul_tracks.read_text()),
                         args.metric_crs, args.distance_m)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
