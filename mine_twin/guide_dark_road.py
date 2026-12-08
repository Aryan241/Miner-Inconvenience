"""Trace a dark road between ordered reviewer clicks in an aligned survey crop."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, mapping
from skimage.graph import route_through_array


def trace(dem, photo, clicks, *, simplify_m=0.0):
    """Use relative darkness and proximity to the clicked route as path costs."""
    if dem.width * dem.height > 2_000_000:
        raise ValueError("Use a DEM crop of at most two million pixels")
    if not dem.crs or not dem.crs.is_projected or dem.crs.linear_units_factor[1] != 1:
        raise ValueError("Use a projected DEM in metres")
    if not isfinite(simplify_m) or simplify_m < 0:
        raise ValueError("Simplification tolerance must be finite and nonnegative")
    with WarpedVRT(photo, crs=dem.crs, transform=dem.transform, width=dem.width,
                   height=dem.height, resampling=Resampling.bilinear) as aligned:
        gray = aligned.read([1, 2, 3]).astype(np.float32).mean(axis=0) / 255
        valid = (aligned.dataset_mask() > 0) & (dem.read_masks(1) > 0)
    # Contrast relative to nearby terrain emphasizes dark pavement in this mode.
    relative = gaussian_filter(gray - gaussian_filter(gray, 14), 2)
    darkness_cost = np.exp(np.clip(16 * relative, -2, 2))
    stations = [dem.index(*point) for point in clicks]
    if len(stations) < 2:
        raise ValueError("Provide at least two ordered clicks")
    for row, col in stations:
        if not (0 <= row < dem.height and 0 <= col < dem.width and valid[row, col]):
            raise ValueError("Every click must lie within valid image and terrain coverage")
    rows, cols = np.indices(gray.shape)
    route = []
    for segment, (start, end) in enumerate(zip(stations, stations[1:])):
        if start == end:
            raise ValueError("Consecutive clicks must be in different pixels")
        dr, dc = np.subtract(end, start)
        fraction = np.clip(((rows - start[0]) * dr + (cols - start[1]) * dc)
                           / (dr**2 + dc**2), 0, 1)
        distance = np.hypot(rows - start[0] - fraction * dr, cols - start[1] - fraction * dc)
        cost = np.where(valid & (distance < 17), darkness_cost + 0.02 * distance, np.inf)
        pixels, _ = route_through_array(cost, start, end, fully_connected=True, geometric=True)
        points = [dem.transform * (col + .5, row + .5) for row, col in pixels]
        if simplify_m:
            simplified = LineString(points).simplify(simplify_m)
            cells = rasterize([simplified], out_shape=valid.shape, transform=dem.transform,
                              all_touched=True).astype(bool)
            if np.all(np.isfinite(cost[cells])):
                points = list(simplified.coords)
        if segment:
            points = points[1:]
        route.extend(points)
    return LineString(route)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", type=Path)
    parser.add_argument("ortho", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--click", nargs=2, type=float, action="append", required=True,
                        metavar=("EASTING", "NORTHING"), help="Repeat in route order, in DEM CRS")
    parser.add_argument("--simplify-m", type=float, default=0.0,
                        help="Optional tolerance to remove vertices between clicks")
    args = parser.parse_args()
    try:
        with rasterio.open(args.dem) as dem, rasterio.open(args.ortho) as photo:
            line = trace(dem, photo, args.click, simplify_m=args.simplify_m)
            geometry = transform_geom(dem.crs, "EPSG:4326", mapping(line))
        result = {"type": "FeatureCollection", "features": [{
            "type": "Feature", "geometry": geometry,
            "properties": {"length_rank": 1, "status": "reviewer_guided_candidate",
                           "click_count": len(args.click),
                           "simplification_tolerance_m": args.simplify_m},
        }]}
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
