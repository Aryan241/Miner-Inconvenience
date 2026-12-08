"""Measure vertical DEM residuals at independent survey checkpoints."""

import argparse
import csv
import json
import math

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import rowcol


def validate_dem(dem, checkpoints, checkpoint_crs):
    results = []
    with rasterio.open(dem) as src, open(checkpoints, newline="", encoding="utf-8-sig") as file:
        if src.crs is None or src.crs != CRS.from_user_input(checkpoint_crs):
            raise ValueError("Checkpoint and DEM coordinate references must match.")
        reader = csv.DictReader(file)
        if not {"id", "x_true", "y_true", "z_true"} <= set(reader.fieldnames or []):
            raise ValueError("Checkpoint CSV requires id,x_true,y_true,z_true columns.")
        elevations = src.read(1, masked=True)
        ids = set()
        for row in reader:
            point_id = row["id"]
            if not point_id or point_id in ids:
                raise ValueError(f"Missing or duplicate checkpoint ID on line {reader.line_num}.")
            ids.add(point_id)
            x, y, z = (float(row[key]) for key in ("x_true", "y_true", "z_true"))
            if not all(map(math.isfinite, (x, y, z))):
                raise ValueError(f"Non-finite coordinate at checkpoint {point_id}.")
            r, c = rowcol(src.transform, x, y)
            result = {"id": point_id, "x": x, "y": y, "reference_z_m": z}
            if not (0 <= r < src.height and 0 <= c < src.width):
                result["status"] = "outside"
            elif np.ma.is_masked(elevations[r, c]) or not np.isfinite(elevations[r, c]):
                result["status"] = "nodata"
            else:
                measured = float(elevations[r, c])
                result.update(status="measured", dem_z_m=measured, residual_m=measured - z)
            results.append(result)
    errors = np.array([row["residual_m"] for row in results if row["status"] == "measured"])
    return {
        "sampling": "containing_pixel",
        "checkpoint_count": len(results),
        "measured_count": len(errors),
        "rmse_m": float(np.sqrt(np.mean(errors ** 2))) if errors.size else None,
        "mae_m": float(np.mean(np.abs(errors))) if errors.size else None,
        "bias_m": float(np.mean(errors)) if errors.size else None,
        "checkpoints": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dem", required=True, help="DEM with elevations in metres")
    parser.add_argument("--checkpoints", required=True,
                        help="CSV of independent points with heights in metres on the DEM's vertical datum")
    parser.add_argument("--checkpoint-crs", required=True, help="Horizontal reference, e.g. EPSG:32643")
    args = parser.parse_args()
    try:
        result = validate_dem(args.dem, args.checkpoints, args.checkpoint_crs)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(2, f"Validation failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["measured_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
