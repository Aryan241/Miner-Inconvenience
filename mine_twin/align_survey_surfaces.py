"""Resample two elevation surveys onto one projected grid over their shared extent."""

import argparse
from math import ceil, floor, isfinite
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds


def align(earlier, later, directory, crs, resolution):
    crs = CRS.from_user_input(crs)
    if not crs.is_projected or crs.linear_units_factor[1] != 1:
        raise ValueError("Use a local projected CRS in metres")
    if not isfinite(resolution) or resolution <= 0:
        raise ValueError("Resolution must be finite and positive")
    with rasterio.open(earlier) as first, rasterio.open(later) as second:
        if first.crs is None or second.crs is None:
            raise ValueError("Both source surveys need a coordinate reference")
        bounds = [transform_bounds(src.crs, crs, *src.bounds) for src in (first, second)]
        left = ceil(max(a[0] for a in bounds) / resolution)
        bottom = ceil(max(a[1] for a in bounds) / resolution)
        right = floor(min(a[2] for a in bounds) / resolution)
        top = floor(min(a[3] for a in bounds) / resolution)
        width, height = right - left, top - bottom
        if width <= 0 or height <= 0:
            raise ValueError("No shared grid at the requested resolution")
        transform = from_origin(left * resolution, top * resolution, resolution, resolution)
        profile = dict(driver="GTiff", count=1, width=width, height=height, dtype="float32",
                       nodata=np.nan, compress="deflate", crs=crs, transform=transform)
        directory.mkdir()
        for name, source in (("earlier", first), ("later", second)):
            # Warp a masked band so internal validity masks also become nodata.
            heights = source.read(1, masked=True).astype(np.float32).filled(np.nan)
            heights[~np.isfinite(heights)] = np.nan
            with rasterio.open(directory / f"{name}.tif", "w", **profile) as target:
                reproject(heights, rasterio.band(target, 1), src_crs=source.crs,
                          src_transform=source.transform, src_nodata=np.nan,
                          resampling=Resampling.bilinear, dst_nodata=np.nan)
                target.update_tags(source_survey=str(source.name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Confirm compatible vertical datums and metre heights beforehand. "
        "Evaluate registration on stable ground before interpreting changes."))
    parser.add_argument("earlier", type=Path)
    parser.add_argument("later", type=Path)
    parser.add_argument("directory", type=Path, help="New output directory")
    parser.add_argument("--crs", required=True)
    parser.add_argument("--resolution-m", type=float, required=True)
    args = parser.parse_args()
    try:
        align(args.earlier, args.later, args.directory, args.crs, args.resolution_m)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
