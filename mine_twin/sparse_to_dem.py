"""
Build a DEM directly from a COLMAP sparse reconstruction.

Phase 1 produces its DEM from the OpenMVS dense cloud. Where OpenMVS is not
installed — no CUDA, no build, or simply a machine that cannot spare the hours
— the sparse reconstruction can still produce a coarse terrain preview.
Absolute survey measurements require independently established control.

Two things it is careful about:

  LEVELLING. A reconstruction without control has no idea which way is up.
  The terrain is broadly planar, so the smallest-variance axis of the point
  cloud is taken as the vertical and oriented toward the cameras, which fly
  above the ground rather than below it.

  SCALE, and admitting when there is none. Structure-from-motion without GCPs
  or geotags recovers shape only up to an unknown scale factor. Rather than
  quietly emitting metres, this records how scale was obtained in a sidecar
  next to the DEM, which every downstream phase reads before deciding what it
  is entitled to conclude. See provenance.py.

Usage:
    python3 -m mine_twin.sparse_to_dem --sparse data/processed/<date>/sparse/0 \\
        --out data/processed/<date>/dem/dem.tif \\
        --scale-source assumed_agl --assumed-agl 80
"""

import argparse
import os
import subprocess
import tempfile

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter

from mine_twin.provenance import write_sidecar


def export_model_as_text(sparse_dir):
    """COLMAP models are binary; ask colmap for a text dump we can parse."""
    if os.path.exists(os.path.join(sparse_dir, "points3D.txt")):
        return sparse_dir, None

    tmp = tempfile.mkdtemp(prefix="colmap_txt_")
    subprocess.run(
        ["colmap", "model_converter", "--input_path", sparse_dir,
         "--output_path", tmp, "--output_type", "TXT"],
        check=True, capture_output=True,
    )
    return tmp, tmp


def read_points(txt_dir, min_track=3, err_percentile=90):
    """
    Read points3D.txt, keeping only well-triangulated points.

    A point seen in a single stereo pair is far less reliable than one tracked
    across several images, and a high reprojection error means the solver
    never really agreed on where it sits. Both make poor ground.
    """
    xyz, err, track = [], [], []
    with open(os.path.join(txt_dir, "points3D.txt")) as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 8:
                continue
            xyz.append([float(p[1]), float(p[2]), float(p[3])])
            err.append(float(p[7]))
            track.append((len(p) - 8) // 2)

    xyz = np.array(xyz)
    err = np.array(err)
    track = np.array(track)
    print(f"  points read          : {len(xyz)}")

    if not err.size:
        raise ValueError("The COLMAP model has no triangulated points")
    keep = (track >= min_track) & (err <= np.percentile(err, err_percentile))
    print(f"  after quality filter : {int(keep.sum())} "
          f"(track>={min_track}, err<p{err_percentile})")
    return xyz[keep]


def read_camera_centres(txt_dir):
    """Camera centres C = -R^T t, from the quaternion/translation in images.txt."""
    with open(os.path.join(txt_dir, "images.txt")) as f:
        lines = [l for l in f if not l.startswith("#")]

    centres = []
    for i in range(0, len(lines), 2):        # every second line is the 2D points
        p = lines[i].split()
        if len(p) < 9:
            continue
        qw, qx, qy, qz = map(float, p[1:5])
        t = np.array(list(map(float, p[5:8])))
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
        ])
        centres.append(-R.T @ t)

    centres = np.array(centres)
    print(f"  camera centres       : {len(centres)}")
    return centres


def level_model(xyz, cams):
    """Rotate so +Z is up, using the terrain's own plane and the cameras above it."""
    centroid = xyz.mean(0)
    _, sv, vt = np.linalg.svd(xyz - centroid, full_matrices=False)

    up = vt[2]                                  # smallest-variance axis
    if np.dot(cams.mean(0) - centroid, up) < 0:  # drones fly above, not below
        up = -up

    rot = np.vstack([vt[0], np.cross(up, vt[0]), up])
    print(f"  planarity (sv ratio) : {sv[2] / sv[0]:.4f}")
    return (xyz - centroid) @ rot.T, (cams - centroid) @ rot.T


def rasterise(pts, res):
    """Median elevation per cell — robust to the odd point floating above ground."""
    x0, x1 = np.percentile(pts[:, 0], [0.5, 99.5])
    y0, y1 = np.percentile(pts[:, 1], [0.5, 99.5])
    inside = ((pts[:, 0] >= x0) & (pts[:, 0] <= x1) &
              (pts[:, 1] >= y0) & (pts[:, 1] <= y1))
    pts = pts[inside]

    width = int((x1 - x0) / res)
    height = int((y1 - y0) / res)
    col = ((pts[:, 0] - x0) / res).astype(int).clip(0, width - 1)
    row = ((y1 - pts[:, 1]) / res).astype(int).clip(0, height - 1)
    flat = row * width + col

    order = np.argsort(flat)
    idx_sorted, z_sorted = flat[order], pts[order, 2]
    uniq, starts = np.unique(idx_sorted, return_index=True)
    bounds = np.append(starts, len(idx_sorted))

    dem = np.full(height * width, np.nan, np.float32)
    for k in range(len(uniq)):
        dem[uniq[k]] = np.median(z_sorted[bounds[k]:bounds[k + 1]])
    dem = dem.reshape(height, width)

    print(f"  DEM grid             : {height} x {width} @ {res} m "
          f"({np.isfinite(dem).mean() * 100:.1f}% cells observed)")
    return dem, x0, y1


def fill_gaps(dem, max_distance_px):
    """
    Nearest-neighbour fill, but only near real observations.

    Sparse clouds leave holes. Interpolating across a small hole is reasonable;
    inventing terrain far from any measured point is not, and on a compliance
    tool that invented ground would be measured and reported as fact.
    """
    known = np.argwhere(np.isfinite(dem))
    unknown = np.argwhere(~np.isfinite(dem))
    if len(known) == 0 or len(unknown) == 0:
        return dem

    dist, idx = cKDTree(known).query(unknown, k=1)
    values = dem[known[:, 0], known[:, 1]][idx]
    values[dist > max_distance_px] = np.nan
    dem[unknown[:, 0], unknown[:, 1]] = values
    print(f"  after gap fill       : {np.isfinite(dem).mean() * 100:.1f}% valid")
    return dem


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sparse", required=True, help="COLMAP sparse model directory")
    ap.add_argument("--out", required=True, help="Output DEM GeoTIFF")
    ap.add_argument("--resolution", type=float, default=0.5, help="Metres per pixel")
    ap.add_argument("--crs", help="Projected metre CRS of an already registered model")
    ap.add_argument("--scale-source", default="assumed_agl",
                    choices=["assumed_agl", "exif_gps", "gcp", "rtk", "ppk",
                             "known_baseline"],
                    help="How scale was obtained. Recorded in the sidecar and "
                         "read by every downstream phase.")
    ap.add_argument("--assumed-agl", type=float, default=80.0,
                    help="Flight height above ground in metres, used only when "
                         "--scale-source is assumed_agl")
    ap.add_argument("--scale", type=float, default=None,
                    help="Explicit metres-per-model-unit, if known independently")
    ap.add_argument("--max-fill-distance", type=float, default=6.0,
                    help="Metres from an observed point beyond which cells are "
                         "left as nodata rather than interpolated")
    args = ap.parse_args()
    if (not np.isfinite(args.resolution) or args.resolution <= 0
            or not np.isfinite(args.max_fill_distance) or args.max_fill_distance < 0
            or (args.scale is not None and (not np.isfinite(args.scale) or args.scale <= 0))
            or not np.isfinite(args.assumed_agl) or args.assumed_agl <= 0):
        ap.error("Resolution, scale and flight height must be positive. Fill distance may be zero.")
    if args.crs:
        crs = rasterio.crs.CRS.from_user_input(args.crs)
        if (not crs.is_projected or crs.linear_units_factor[1] != 1
                or args.scale_source in {"assumed_agl", "known_baseline"}
                or (args.scale is not None and args.scale != 1)):
            ap.error("--crs requires an already registered model in projected metres")

    print("=" * 60)
    print("Sparse reconstruction -> DEM")
    print("=" * 60)

    txt_dir, tmp_dir = export_model_as_text(args.sparse)
    try:
        xyz = read_points(txt_dir)
        cams = read_camera_centres(txt_dir)
        if len(xyz) == 0 or len(cams) == 0:
            raise SystemExit("ERROR: empty reconstruction")

        if args.crs:
            pts = xyz
            agl_model = None
        else:
            pts, cam_pts = level_model(xyz, cams)
            agl_model = np.median(cam_pts[:, 2]) - np.median(pts[:, 2])

        # --- scale ----------------------------------------------------------
        if args.scale is not None:
            scale = args.scale
        elif args.scale_source == "assumed_agl":
            if not np.isfinite(agl_model) or agl_model <= 0:
                raise ValueError("The camera centres must be above the estimated terrain plane")
            scale = args.assumed_agl / agl_model
        else:
            # Georeferenced models arrive already in metres.
            scale = 1.0

        pts = pts * scale
        print(f"  scale                : {scale:.4f} m/unit "
              f"(source: {args.scale_source})")
        print(f"  site extent          : {np.ptp(pts[:, 0]):.1f} x "
              f"{np.ptp(pts[:, 1]):.1f} m, relief {np.ptp(pts[:, 2]):.1f} m")

        # --- raster ----------------------------------------------------------
        dem, x0, y1 = rasterise(pts, args.resolution)
        dem = fill_gaps(dem, args.max_fill_distance / args.resolution)

        valid = np.isfinite(dem)
        smoothed = median_filter(np.where(valid, dem, np.nanmedian(dem)), size=5)
        dem = np.where(valid, smoothed, -9999).astype(np.float32)

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with rasterio.open(
            args.out, "w", driver="GTiff",
            height=dem.shape[0], width=dem.shape[1], count=1,
            dtype="float32", crs=args.crs, nodata=-9999,
            transform=from_origin(x0, y1, args.resolution, args.resolution),
        ) as dst:
            dst.write(dem, 1)
        print(f"\n  DEM written          : {args.out}")

        sidecar = write_sidecar(
            args.out,
            scale_source=args.scale_source,
            scale_m_per_unit=float(scale),
            assumed_agl_m=(args.assumed_agl
                           if args.scale_source == "assumed_agl" else None),
            resolution_m=args.resolution,
            source_model=args.sparse,
            points_used=int(len(pts)),
            coordinate_frame="projected" if args.crs else "local",
            note=("Scale derived from an assumed flight height; nothing in this "
                  "model was surveyed. Absolute lengths are not certifiable."
                  if args.scale_source == "assumed_agl" else None),
        )
        print(f"  provenance sidecar   : {sidecar}")

        if args.scale_source == "assumed_agl":
            print("\n  ! Scale is ASSUMED. Downstream width, berm, volume and")
            print("    ponding-depth checks will report INDETERMINATE.")
    finally:
        if tmp_dir:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
