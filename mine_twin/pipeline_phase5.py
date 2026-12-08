"""
Phase 5: Face/Dump Slope & Volumetric Monitoring

Takes two DEM epochs for volumetric change detection, and a dense point cloud
for bench/dump face slope angle analysis.

Approach:
  1. DEM differencing: compute elevation change between two survey epochs,
     calculate net/cut/fill volumes.
  2. Slope angle analysis: segment the point cloud into near-vertical patches
     (bench faces, dump slopes), fit local planes via RANSAC, and check
     the face angle against DGMS limits.

Outputs:
  - volume_report.json: volumetric change summary
  - slope_report.json: per-face slope angle compliance flags
"""

import argparse
import os
import json
import yaml
import numpy as np
import rasterio
from rasterio.transform import xy
from datetime import datetime


# ---------------------------------------------------------------------------
# Volumetric change detection
# ---------------------------------------------------------------------------

def compute_volumetric_change(
    dem_path_1, dem_path_2, area_mask=None, *, output_path=None, min_change_m=0.0,
    stable_mask=None
):
    """
    Compute volumetric change between two DEM epochs.

    Returns:
        dict with net_volume, cut_volume, fill_volume, and change_map path.
    """
    if not np.isfinite(min_change_m) or min_change_m < 0:
        raise ValueError("Minimum elevation change must be finite and nonnegative.")
    print(f"\n  Epoch 1 (previous): {dem_path_1}")
    print(f"  Epoch 2 (current):  {dem_path_2}")

    with rasterio.open(dem_path_1) as src1, rasterio.open(dem_path_2) as src2:
        dem1 = src1.read(1).astype(np.float64)
        dem2 = src2.read(1).astype(np.float64)
        transform = src1.transform
        meta = src1.meta.copy()

        if dem1.shape != dem2.shape:
            raise ValueError(
                f"DEM shapes do not match: {dem1.shape} vs {dem2.shape}. "
                "DEMs must be co-registered and aligned before differencing."
            )

        if (src1.crs is None or src1.crs != src2.crs
                or not src1.crs.is_projected
                or src1.crs.linear_units_factor[1] != 1.0):
            raise ValueError("DEMs must share a projected coordinate reference in metres.")
        if transform != src2.transform:
            raise ValueError("DEM grids differ. Align both surveys to the same grid before differencing.")
        pixel_area = abs(transform.a * transform.e - transform.b * transform.d)
        if not np.isfinite(pixel_area) or pixel_area <= 0:
            raise ValueError("DEM grid must have a finite, positive pixel area.")

        # Valid data mask
        valid = (np.isfinite(dem1) & np.isfinite(dem2) &
                 (src1.read_masks(1) > 0) & (src2.read_masks(1) > 0))
        def read_area(path):
            with rasterio.open(path) as mask:
                if (mask.shape != src1.shape or mask.transform != transform
                        or mask.crs != src1.crs):
                    raise ValueError("Area mask must match the DEM grid and coordinate reference.")
                return mask.read(1, masked=True).filled(0) > 0

        stable_ground = None
        if stable_mask is not None:
            stable = read_area(stable_mask)
            shared_stable = stable & valid
            if not shared_stable.any():
                raise ValueError("The stable area has no common valid elevation cells.")
            residuals = dem2[shared_stable] - dem1[shared_stable]
            stable_ground = {
                "mask": os.fspath(stable_mask),
                "valid_cells": int(residuals.size),
                "coverage_fraction": float(shared_stable.sum() / stable.sum()),
                "bias_m": float(residuals.mean()),
                "rmse_m": float(np.sqrt(np.mean(residuals ** 2))),
                "median_residual_m": float(np.median(residuals)),
                "p95_absolute_residual_m": float(np.percentile(np.abs(residuals), 95)),
            }
        requested = (read_area(area_mask) if area_mask is not None
                     else np.ones(dem1.shape, dtype=bool))
        valid &= requested
        if not valid.any():
            raise ValueError("The selected area has no common valid elevation cells.")

        # Elevation change: positive = material added (fill), negative = removed (cut)
        diff = np.where(valid, dem2 - dem1, 0.0)
        below_threshold = valid & (diff != 0) & (np.abs(diff) < min_change_m)
        excluded_cut = -float(diff[below_threshold & (diff < 0)].sum()) * pixel_area
        excluded_fill = float(diff[below_threshold & (diff > 0)].sum()) * pixel_area
        # Keep valid cells in the coverage denominator. The exported change
        # map and totals both describe the same thresholded surface.
        diff[below_threshold] = 0

        cut_mask = diff < 0
        fill_mask = diff > 0

        cut_volume = abs(np.sum(diff[cut_mask & valid])) * pixel_area
        fill_volume = np.sum(diff[fill_mask & valid]) * pixel_area
        net_volume = np.sum(diff[valid]) * pixel_area

        print(f"\n  Valid pixels: {valid.sum()}")
        print(f"  Pixel area:   {pixel_area:.4f} m²")
        print(f"  Cut volume:   {cut_volume:,.1f} m³ (material removed)")
        print(f"  Fill volume:  {fill_volume:,.1f} m³ (material added)")
        print(f"  Net volume:   {net_volume:+,.1f} m³")

        # Save change map
        change_map_path = (os.fspath(output_path) if output_path is not None
                           else os.path.splitext(dem_path_2)[0] + "_change_map.tif")
        meta.update(dtype='float32', count=1, nodata=np.nan)
        with rasterio.open(change_map_path, 'w', **meta) as dst:
            dst.write(np.where(valid, diff, np.nan).astype(np.float32), 1)
        print(f"  Change map saved to: {change_map_path}")

        # Statistics
        if valid.any():
            stats = {
                "max_cut_m": round(max(0.0, -float(diff[valid].min())), 3),
                "max_fill_m": round(max(0.0, float(diff[valid].max())), 3),
                "mean_change_m": round(float(diff[valid].mean()), 3),
                "std_change_m": round(float(diff[valid].std()), 3),
            }
        else:
            stats = {}

        return {
            "area_mask": os.fspath(area_mask) if area_mask is not None else None,
            "stable_ground": stable_ground,
            "requested_area_m2": float(requested.sum()) * pixel_area,
            "coverage_fraction": float(valid.sum() / requested.sum()),
            "min_change_m": float(min_change_m),
            "below_threshold_area_m2": float(below_threshold.sum()) * pixel_area,
            "below_threshold_cut_m3": excluded_cut,
            "below_threshold_fill_m3": excluded_fill,
            "dem_epoch1": os.fspath(dem_path_1),
            "dem_epoch2": os.fspath(dem_path_2),
            "cut_volume_m3": round(cut_volume, 1),
            "fill_volume_m3": round(fill_volume, 1),
            "net_volume_m3": round(net_volume, 1),
            "valid_area_m2": round(float(valid.sum()) * pixel_area, 1),
            "change_map": change_map_path,
            **stats,
        }


# ---------------------------------------------------------------------------
# Point cloud slope analysis via RANSAC plane fitting
# ---------------------------------------------------------------------------

def load_point_cloud(path):
    """
    Load a point cloud from PLY, XYZ, or OBJ file.
    Returns Nx3 numpy array of [X, Y, Z].
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == '.xyz' or ext == '.txt':
        print(f"  Loading XYZ point cloud from {path}")
        points = np.loadtxt(path, usecols=(0, 1, 2))
        return points

    # Use trimesh for PLY, OBJ, etc.
    try:
        import trimesh
        print(f"  Loading point cloud from {path} via trimesh")
        mesh = trimesh.load(path, process=False)
        if hasattr(mesh, 'vertices') and len(mesh.vertices) > 0:
            return np.array(mesh.vertices)
        else:
            raise ValueError("No vertices found in mesh file.")
    except Exception as e:
        print(f"  WARNING: Failed to load point cloud: {e}")
        try:
            import open3d as o3d
            print(f"  Trying open3d for {path}...")
            pcd = o3d.io.read_point_cloud(str(path))
            if not pcd.is_empty():
                return np.asarray(pcd.points)
            else:
                raise ValueError("open3d loaded empty point cloud")
        except ImportError:
            print("  open3d is not installed. Skipping slope analysis...")
            return np.array([])


def fit_plane_ransac(points, max_iterations=100, distance_threshold=0.1):
    """
    Fit a plane to a set of 3D points using RANSAC.

    Returns:
        normal: unit normal vector of the best-fit plane (3,)
        inlier_ratio: fraction of points within distance_threshold of the plane
    """
    best_inliers = 0
    best_normal = None
    n_points = len(points)

    if n_points < 3:
        return None, 0.0

    for _ in range(max_iterations):
        # Random sample of 3 points
        idx = np.random.choice(n_points, 3, replace=False)
        p0, p1, p2 = points[idx]

        # Compute normal via cross product
        v1 = p1 - p0
        v2 = p2 - p0
        normal = np.cross(v1, v2)
        norm_len = np.linalg.norm(normal)

        if norm_len < 1e-10:
            continue  # Degenerate triangle
        normal = normal / norm_len

        # Distance of all points from this plane
        d = abs(np.dot(points - p0, normal))
        inliers = np.sum(d < distance_threshold)

        if inliers > best_inliers:
            best_inliers = inliers
            best_normal = normal

    inlier_ratio = best_inliers / n_points if n_points > 0 else 0.0
    return best_normal, inlier_ratio


def analyze_slope_angles(point_cloud_path, rules, grid_size=5.0,
                         min_points_per_cell=20, min_slope_deg=30.0):
    """
    Segment the point cloud into a spatial grid, fit planes to each cell,
    and check the face angle against DGMS limits.

    Only analyzes cells where the fitted plane is steeper than min_slope_deg
    (i.e., bench faces and dump slopes, not flat road surfaces).

    Args:
        point_cloud_path: Path to PLY/XYZ file
        rules: DGMS rules dict from config/config.yaml
        grid_size: Spatial grid cell size in meters
        min_points_per_cell: Minimum points needed to fit a plane
        min_slope_deg: Only analyze cells steeper than this (skip flat areas)

    Returns:
        List of per-cell slope analysis results.
    """
    points = load_point_cloud(point_cloud_path)
    print(f"  Loaded {len(points)} points.")
    if len(points) == 0:
        return [], []

    bench_face_max = rules['slope_angles']['bench_face_max_deg']
    dump_slope_max = rules['slope_angles']['dump_slope_max_deg']
    overall_cap = rules['slope_angles']['overall_bench_angle_cap_deg']

    # Spatial grid
    x_min, y_min = points[:, 0].min(), points[:, 1].min()
    x_max, y_max = points[:, 0].max(), points[:, 1].max()

    nx = max(1, int(np.ceil((x_max - x_min) / grid_size)))
    ny = max(1, int(np.ceil((y_max - y_min) / grid_size)))

    print(f"  Grid: {nx} × {ny} cells ({grid_size}m spacing)")

    # Assign each point to a grid cell
    cell_x = ((points[:, 0] - x_min) / grid_size).astype(int)
    cell_y = ((points[:, 1] - y_min) / grid_size).astype(int)
    cell_x = np.clip(cell_x, 0, nx - 1)
    cell_y = np.clip(cell_y, 0, ny - 1)

    results = []
    violations = []

    for ix in range(nx):
        for iy in range(ny):
            mask = (cell_x == ix) & (cell_y == iy)
            cell_points = points[mask]

            if len(cell_points) < min_points_per_cell:
                continue

            # Fit plane via RANSAC
            normal, inlier_ratio = fit_plane_ransac(
                cell_points, max_iterations=200, distance_threshold=0.15
            )

            if normal is None:
                continue

            # Angle of the face = angle between the normal and the vertical (Z axis)
            # A vertical face has normal horizontal → angle with Z = 90°
            face_angle = np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1)))

            if face_angle < min_slope_deg:
                continue  # Skip flat areas

            # Centroid of the cell
            centroid = cell_points.mean(axis=0)

            result = {
                "cell": (ix, iy),
                "centroid": {
                    "x": round(float(centroid[0]), 3),
                    "y": round(float(centroid[1]), 3),
                    "z": round(float(centroid[2]), 3),
                },
                "face_angle_deg": round(face_angle, 1),
                "inlier_ratio": round(inlier_ratio, 3),
                "num_points": int(mask.sum()),
            }

            # Check against DGMS limits
            is_violation = False
            violation_clause = None

            if face_angle > bench_face_max:
                is_violation = True
                violation_clause = (f"Bench face angle {face_angle:.1f}° exceeds "
                                    f"{bench_face_max:.0f}° limit")
            elif face_angle > dump_slope_max:
                # Could be a dump slope violation if this is a dump area
                # (distinguishing bench from dump requires additional context)
                result["note"] = (f"Angle {face_angle:.1f}° exceeds dump slope "
                                  f"limit ({dump_slope_max:.0f}°) but within "
                                  f"bench face limit ({bench_face_max:.0f}°)")

            result["compliant"] = not is_violation
            if is_violation:
                result["violation"] = violation_clause
                violations.append(result)

            results.append(result)

    print(f"  Analyzed {len(results)} steep cells (>{min_slope_deg}° face angle)")
    print(f"  Slope candidates for review: {len(violations)}")

    return results, violations


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Slope analysis from a DEM (no dense point cloud required)
# ---------------------------------------------------------------------------
#
# analyze_slope_angles() needs a fused dense cloud from OpenMVS. That build is
# CUDA-only in practice and takes hours, so on many machines the point cloud
# simply does not exist and bench-face compliance goes unchecked entirely.
#
# A DEM already encodes the information: the gradient of the surface IS the
# face angle. It is coarser than plane-fitting a dense cloud — a 0.5 m grid
# smooths the crest and toe of a face — but it is real measured geometry, and
# it has one notable property: an ANGLE is invariant under uniform scaling,
# because the horizontal and vertical axes scale together. So unlike volumes
# or widths, face angles remain certifiable even on a model whose absolute
# scale was never surveyed.

def analyze_slope_angles_from_dem(dem_path, rules, min_face_area_m2=25.0,
                                  steep_threshold_deg=None, *, face_output=None):
    """
    Find contiguous steep faces in a DEM and check them against DGMS limits.

    Returns (faces, violations). Each face carries its area, its mean and
    maximum angle, its centroid, and which limit it was judged against.
    """
    from scipy import ndimage
    from rasterio.features import shapes
    from rasterio.warp import transform_geom
    from skimage.measure import label, regionprops

    bench_max = rules['slope_angles']['bench_face_max_deg']
    dump_max = rules['slope_angles']['dump_slope_max_deg']

    # Anything steeper than the gentler of the two limits is worth measuring.
    if steep_threshold_deg is None:
        steep_threshold_deg = min(bench_max, dump_max)

    with rasterio.open(dem_path) as src:
        dem = src.read(1, masked=True).astype(np.float64).filled(np.nan)
        transform = src.transform
        crs = src.crs
        if not crs or not crs.is_projected or crs.linear_units_factor[1] != 1:
            raise ValueError("Slope screening requires a projected DEM in metres.")
        if dem.shape[0] < 3 or dem.shape[1] < 3 or not transform.is_rectilinear or not transform.a or not transform.e:
            raise ValueError("Slope screening requires a north-aligned DEM with at least three rows and columns.")

    valid = np.isfinite(dem)
    res_x, res_y = abs(transform.a), abs(transform.e)
    px_area = res_x * res_y

    # Gradient over a nodata-free surface, then discard results that leaned on
    # filled values — a fake edge at a data boundary reads as a vertical cliff.
    work = np.where(valid, dem, 0)
    dz_dy, dz_dx = np.gradient(work, res_y, res_x)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))

    trustworthy = ndimage.binary_erosion(valid, np.ones((3, 3), dtype=bool))
    slope_deg = np.where(trustworthy, slope_deg, np.nan)

    steep = np.nan_to_num(slope_deg, nan=0.0) > steep_threshold_deg
    steep = ndimage.binary_opening(steep, np.ones((3, 3), dtype=bool))

    labelled = label(steep)
    faces, violations = [], []
    timestamp = datetime.utcnow().isoformat()

    for region in regionprops(labelled):
        if region.area * px_area < min_face_area_m2:
            continue

        cells = slope_deg[region.slice][region.image]
        cells = cells[np.isfinite(cells)]
        if cells.size == 0:
            continue

        row, col = region.centroid
        cx, cy = xy(transform, row, col)
        mean_angle = float(np.mean(cells))
        # 95th rather than absolute max: one noisy cell should not define a face.
        p95_angle = float(np.percentile(cells, 95))

        # Without imagery we cannot tell a cut bench from a dumped spoil pile,
        # so each face is reported against both limits and labelled as such.
        face = {
            "face_id": int(region.label),
            "centroid": {"x": round(float(cx), 2), "y": round(float(cy), 2)},
            "area_m2": round(region.area * px_area, 1),
            "mean_angle_deg": round(mean_angle, 1),
            "p95_angle_deg": round(p95_angle, 1),
            "exceeds_bench_limit": bool(p95_angle > bench_max),
            "exceeds_dump_limit": bool(p95_angle > dump_max),
            "bench_face_max_deg": bench_max,
            "dump_slope_max_deg": dump_max,
            "classification": "unclassified — bench vs dump needs imagery "
                              "or a mine plan",
            "timestamp": timestamp,
        }
        faces.append(face)

        if face["exceeds_bench_limit"]:
            violations.append({
                "violation_type": "bench_face_angle",
                "measured_value": face["p95_angle_deg"],
                "unit": "deg",
                "threshold": bench_max,
                "dgms_clause": "DGMS Technical Circular (bench face angle)",
                "location": face["centroid"],
                "area_m2": face["area_m2"],
                "timestamp": timestamp,
            })
        elif face["exceeds_dump_limit"]:
            violations.append({
                "violation_type": "dump_slope_angle",
                "measured_value": face["p95_angle_deg"],
                "unit": "deg",
                "threshold": dump_max,
                "dgms_clause": "DGMS Technical Circular (dump slope angle)",
                "location": face["centroid"],
                "area_m2": face["area_m2"],
                "timestamp": timestamp,
                "note": "Exceeds the dump limit but not the bench limit. "
                        "Only a breach if this face is a waste dump.",
            })

    faces.sort(key=lambda f: f["p95_angle_deg"], reverse=True)
    if face_output is not None:
        properties = {row["face_id"]: row for row in faces}
        include = np.isin(labelled, list(properties))
        features = []
        from shapely.geometry import mapping, shape
        from shapely.ops import unary_union

        parts = {}
        for geometry, face_id in shapes(labelled.astype("int32"), mask=include, transform=transform):
            parts.setdefault(int(face_id), []).append(shape(geometry))
        for face_id, polygons in parts.items():
            row = properties[face_id]
            features.append({
                "type": "Feature",
                "geometry": transform_geom(crs, "EPSG:4326", mapping(unary_union(polygons))),
                "properties": {
                    **{key: row[key] for key in ("face_id", "area_m2", "mean_angle_deg", "p95_angle_deg")},
                    "classification": "unclassified",
                    "status": "geometry_screening",
                },
            })
        with open(face_output, "x", encoding="utf-8") as stream:
            json.dump({"type": "FeatureCollection", "features": features}, stream, allow_nan=False)
    print(f"  Faces steeper than {steep_threshold_deg:.0f}deg: {len(faces)} "
          f"(min area {min_face_area_m2:.0f} m2)")
    print(f"  Exceeding bench limit ({bench_max:.0f}deg): "
          f"{sum(f['exceeds_bench_limit'] for f in faces)}")
    print(f"  Exceeding dump limit ({dump_max:.0f}deg): "
          f"{sum(f['exceeds_dump_limit'] for f in faces)}")
    return faces, violations


def main():
    parser = argparse.ArgumentParser(
        description="Phase 5: Face/Dump Slope & Volumetric Monitoring"
    )
    parser.add_argument("--config", default="config/config.yaml",
                        help="Path to config file")
    parser.add_argument("--dem_current", default=None,
                        help="Path to current epoch DEM")
    parser.add_argument("--dem_previous", default=None,
                        help="Path to previous epoch DEM")
    parser.add_argument("--area-mask", help="Reviewed positive-cell mask on the DEM grid")
    parser.add_argument("--stable-mask", help="Independent unchanged ground mask for elevation residuals")
    parser.add_argument("--change-output", help="Output path for the change GeoTIFF")
    parser.add_argument("--min-change-m", type=float, default=0.0,
                        help="Set smaller absolute elevation changes to zero in totals and raster")
    parser.add_argument("--point_cloud", default=None,
                        help="Path to dense point cloud (.ply/.xyz)")
    parser.add_argument("--output", default="phase5_report.json",
                        help="Output report JSON")
    parser.add_argument("--grid_size", type=float, default=5.0,
                        help="Grid cell size for point-cloud slope analysis (meters)")
    parser.add_argument("--dem_slopes", action="store_true",
                        help="Analyse face angles from --dem_current instead of "
                             "a dense point cloud. Coarser, but needs no "
                             "OpenMVS build, and angles stay valid even when "
                             "the model's absolute scale is unsurveyed.")
    parser.add_argument("--min_face_area", type=float, default=25.0,
                        help="Smallest contiguous steep area to report, m2 "
                             "(default: 25)")
    parser.add_argument("--face-output", help="New GeoJSON file for DEM slope screening areas")
    args = parser.parse_args()
    if args.face_output and (not args.dem_slopes or not args.dem_current or args.point_cloud):
        parser.error("--face-output requires --dem_slopes and --dem_current without --point_cloud")
    if args.face_output and any(path and os.path.realpath(path) == os.path.realpath(args.face_output)
                                for path in (args.output, args.change_output,
                                             os.path.splitext(args.dem_current)[0] + "_change_map.tif")):
        parser.error("--face-output needs its own path")

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    rules = config['dgms_rules']

    print("=" * 60)
    print("Phase 5: Face/Dump Slope & Volumetric Monitoring")
    print("=" * 60)

    report = {"timestamp": datetime.utcnow().isoformat()}

    # --- Volumetric Change ---
    if args.dem_current and args.dem_previous:
        if not os.path.exists(args.dem_current):
            raise FileNotFoundError(f"Current DEM not found: {args.dem_current}")
        if not os.path.exists(args.dem_previous):
            raise FileNotFoundError(f"Previous DEM not found: {args.dem_previous}")

        print("\n[1/2] Computing volumetric change...")
        vol_result = compute_volumetric_change(
            args.dem_previous, args.dem_current, args.area_mask,
            output_path=args.change_output, min_change_m=args.min_change_m,
            stable_mask=args.stable_mask,
        )
        report["volumetric_change"] = vol_result
    else:
        print("\n[1/2] Skipping volumetric change (need both --dem_current and --dem_previous)")

    # --- Slope Analysis ---
    if args.point_cloud:
        if not os.path.exists(args.point_cloud):
            raise FileNotFoundError(f"Point cloud not found: {args.point_cloud}")

        print("\n[2/2] Analyzing slope angles...")
        all_results, violations = analyze_slope_angles(
            args.point_cloud, rules, grid_size=args.grid_size
        )
        report["slope_analysis"] = {
            "point_cloud": args.point_cloud,
            "grid_size_m": args.grid_size,
            "total_steep_cells": len(all_results),
            "total_candidates": len(violations),
            "bench_face_max_deg": rules['slope_angles']['bench_face_max_deg'],
            "dump_slope_max_deg": rules['slope_angles']['dump_slope_max_deg'],
            "candidates": [
                {**{k: v for k, v in row.items() if k != "compliant"},
                 "status": "INDETERMINATE",
                 "blocked_by": ["feature_type_and_rule_applicability_unverified"]}
                for row in violations
            ],
        }
    elif args.dem_slopes and args.dem_current:
        if not os.path.exists(args.dem_current):
            raise FileNotFoundError(f"DEM not found: {args.dem_current}")

        print("\n[2/2] Analyzing slope angles from DEM...")
        faces, violations = analyze_slope_angles_from_dem(
            args.dem_current, rules, min_face_area_m2=args.min_face_area,
            face_output=args.face_output,
        )
        for v in violations:
            v.pop("dgms_clause", None)
            v.pop("note", None)
            v["status"] = "INDETERMINATE"
            v["blocked_by"] = ["feature_type_and_rule_applicability_unverified"]

        report["slope_analysis"] = {
            "source": "dem",
            "dem": args.dem_current,
            "method": "surface gradient over contiguous steep regions",
            "total_faces": len(faces),
            "total_candidates": len(violations),
            "bench_face_max_deg": rules['slope_angles']['bench_face_max_deg'],
            "dump_slope_max_deg": rules['slope_angles']['dump_slope_max_deg'],
            "candidates": violations,
            "faces": faces[:50],
            "face_geometry": args.face_output,
        }
    else:
        print("\n[2/2] Skipping slope analysis "
              "(pass --point_cloud, or --dem_slopes with --dem_current)")

    if "slope_analysis" in report:
        report["slope_analysis"]["analysis_type"] = "geometry_screening"
    # Save report
    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Phase 5 report saved to: {args.output}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
