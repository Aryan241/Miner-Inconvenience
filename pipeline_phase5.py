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

def compute_volumetric_change(dem_path_1, dem_path_2):
    """
    Compute volumetric change between two DEM epochs.

    Returns:
        dict with net_volume, cut_volume, fill_volume, and change_map path.
    """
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

        pixel_area = abs(transform.a * transform.e)  # m² per pixel

        # Valid data mask
        nodata1 = src1.nodata if src1.nodata is not None else -9999
        nodata2 = src2.nodata if src2.nodata is not None else -9999
        valid = (np.isfinite(dem1) & np.isfinite(dem2) &
                 (dem1 > nodata1 + 1) & (dem2 > nodata2 + 1))

        # Elevation change: positive = material added (fill), negative = removed (cut)
        diff = np.where(valid, dem2 - dem1, 0.0)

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
        change_map_path = os.path.splitext(dem_path_2)[0] + "_change_map.tif"
        meta.update(dtype='float32', count=1, nodata=0.0)
        with rasterio.open(change_map_path, 'w', **meta) as dst:
            dst.write(diff.astype(np.float32), 1)
        print(f"  Change map saved to: {change_map_path}")

        # Statistics
        if valid.any():
            stats = {
                "max_cut_m": round(float(abs(diff[valid].min())), 3),
                "max_fill_m": round(float(diff[valid].max()), 3),
                "mean_change_m": round(float(diff[valid].mean()), 3),
                "std_change_m": round(float(diff[valid].std()), 3),
            }
        else:
            stats = {}

        return {
            "dem_epoch1": dem_path_1,
            "dem_epoch2": dem_path_2,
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
        rules: DGMS rules dict from config.yaml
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

    nx = int(np.ceil((x_max - x_min) / grid_size))
    ny = int(np.ceil((y_max - y_min) / grid_size))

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
            # The face angle = 90° - angle_with_z
            cos_angle = abs(normal[2])  # dot product with [0,0,1]
            angle_with_z = np.degrees(np.arccos(np.clip(cos_angle, 0, 1)))
            face_angle = 90.0 - angle_with_z  # 0° = flat, 90° = vertical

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
    print(f"  Violations: {len(violations)}")

    return results, violations


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 5: Face/Dump Slope & Volumetric Monitoring"
    )
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config file")
    parser.add_argument("--dem_current", default=None,
                        help="Path to current epoch DEM")
    parser.add_argument("--dem_previous", default=None,
                        help="Path to previous epoch DEM")
    parser.add_argument("--point_cloud", default=None,
                        help="Path to dense point cloud (.ply/.xyz)")
    parser.add_argument("--output", default="phase5_report.json",
                        help="Output report JSON")
    parser.add_argument("--grid_size", type=float, default=5.0,
                        help="Grid cell size for slope analysis (meters)")
    args = parser.parse_args()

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
        vol_result = compute_volumetric_change(args.dem_previous, args.dem_current)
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
            "total_violations": len(violations),
            "bench_face_max_deg": rules['slope_angles']['bench_face_max_deg'],
            "dump_slope_max_deg": rules['slope_angles']['dump_slope_max_deg'],
            "violations": violations,
        }
    else:
        print("\n[2/2] Skipping slope analysis (no --point_cloud provided)")

    # Save report
    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Phase 5 report saved to: {args.output}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
