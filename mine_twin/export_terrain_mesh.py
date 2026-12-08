"""Export an elevation raster as a terrain mesh."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio


def export(dem, output, stride, *, local_preview=False, origin=None):
    if stride < 1:
        raise ValueError("Stride must be at least one")
    with rasterio.open(dem) as source:
        if source.crs is None and local_preview:
            crs = "local_preview"
        elif source.crs and source.crs.is_projected and source.crs.linear_units_factor[1] == 1:
            crs = source.crs.to_string()
        else:
            raise ValueError("Use a projected DEM in metres")
        elevations = source.read(1, masked=True).astype(np.float32).filled(np.nan)
        grid = source.transform

    heights = elevations[::stride, ::stride]
    valid = np.isfinite(heights)
    # Require coverage throughout each downsampled cell to avoid spanning holes.
    full_valid = np.isfinite(elevations)
    missing = np.pad((~full_valid).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sample_rows = np.arange(0, heights.shape[0] * stride, stride)
    sample_cols = np.arange(0, heights.shape[1] * stride, stride)
    start_rows, end_rows = sample_rows[:-1], sample_rows[1:] + 1
    start_cols, end_cols = sample_cols[:-1], sample_cols[1:] + 1
    cells = (missing[np.ix_(end_rows, end_cols)] - missing[np.ix_(start_rows, end_cols)]
             - missing[np.ix_(end_rows, start_cols)] + missing[np.ix_(start_rows, start_cols)]) == 0
    if not cells.any():
        raise ValueError("No complete terrain cells at the requested stride")

    ids = np.zeros(heights.shape, dtype=int)
    ids[valid] = np.arange(valid.sum())
    row, col = np.nonzero(valid)
    x, y = grid * (col * stride + .5, row * stride + .5)
    if origin is None:
        origin = [float(x[0]), float(y[0]), float(heights[valid].min())]
    elif len(origin) != 3 or not np.isfinite(origin).all():
        raise ValueError("Origin must contain three finite coordinates")
    vertices = np.column_stack((x - origin[0], y - origin[1], heights[valid] - origin[2]))
    a = ids[:-1, :-1][cells]
    b = ids[:-1, 1:][cells]
    c = ids[1:, :-1][cells]
    d = ids[1:, 1:][cells]
    faces = np.column_stack((np.full(2 * len(a), 3),
                             np.vstack((np.column_stack((a, c, b)),
                                        np.column_stack((b, c, d))))))
    origin_label = "origin_xyz_local" if crs == "local_preview" else "origin_xyz_m"
    with output.open("x", encoding="utf-8") as stream:
        stream.write(
            f"ply\nformat ascii 1.0\ncomment source {dem.name}\n"
            f"comment horizontal_crs {crs}\ncomment {origin_label} {' '.join(map(str, origin))}\n"
            f"element vertex {len(vertices)}\nproperty double x\nproperty double y\n"
            f"property double z\nelement face {len(faces)}\n"
            "property list uchar int vertex_indices\nend_header\n"
        )
        np.savetxt(stream, vertices, fmt="%.5f")
        np.savetxt(stream, faces, fmt="%d")
    return {"horizontal_crs": crs, origin_label: origin, "stride": stride,
            "vertices": len(vertices), "triangles": len(faces)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dem", type=Path)
    parser.add_argument("output", type=Path, help="Path for a new PLY mesh")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--origin", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Reuse one coordinate origin across survey dates")
    parser.add_argument("--local-preview", action="store_true",
                        help="Allow a DEM without a CRS for visual review")
    args = parser.parse_args()
    try:
        print(json.dumps(export(args.dem, args.output, args.stride,
                                local_preview=args.local_preview, origin=args.origin)))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
