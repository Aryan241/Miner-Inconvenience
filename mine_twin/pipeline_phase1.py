import os
import subprocess
import yaml
import argparse
import numpy as np
from pathlib import Path


def run_command(cmd, cwd=None, ignore_errors=False):
    """Run a shell command, optionally ignoring errors."""
    print(f"Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd, cwd=cwd, text=True, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        if result.stdout:
            # Print last 20 lines to avoid flooding
            lines = result.stdout.strip().split('\n')
            if len(lines) > 20:
                print(f"  ... ({len(lines) - 20} lines omitted)")
            for line in lines[-20:]:
                print(f"  {line}")
    except subprocess.CalledProcessError as e:
        if ignore_errors:
            print(f"Warning: Command failed (ignored): {' '.join(cmd)}")
            if e.stdout:
                for line in e.stdout.strip().split('\n')[-5:]:
                    print(f"  {line}")
        else:
            print(f"ERROR output:\n{e.stdout}")
            raise RuntimeError(
                f"Command failed with exit code {e.returncode}:\n{' '.join(cmd)}"
            )
    except FileNotFoundError:
        if ignore_errors:
            print(f"Warning: Tool not found (ignored): {cmd[0]}")
        else:
            raise RuntimeError(f"Tool not found: {cmd[0]}")


def check_tool_exists(tool_name):
    """Check if a CLI tool is on PATH."""
    try:
        subprocess.run(
            ["which", tool_name], check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def detect_gpu():
    """Check if COLMAP was compiled with CUDA support."""
    try:
        result = subprocess.run(
            ["colmap", "feature_extractor", "--help"],
            capture_output=True, text=True
        )
        # If --SiftExtraction.use_gpu appears in help, CUDA build
        if "use_gpu" in result.stdout:
            return True
    except Exception:
        pass
    return False


def run_colmap_sparse(raw_dir, sparse_dir, db_path, use_gpu):
    """Run COLMAP sparse reconstruction: feature extraction, matching, SfM."""
    print("\n=== COLMAP Sparse Reconstruction ===")

    gpu_flag = "1" if use_gpu else "0"

    # 1. Feature Extraction
    cmd = [
        "colmap", "feature_extractor",
        "--database_path", str(db_path),
        "--image_path", str(raw_dir),
    ]
    if use_gpu:
        cmd += ["--SiftExtraction.use_gpu", gpu_flag]
    run_command(cmd)

    # 2. Exhaustive Matching
    cmd = [
        "colmap", "exhaustive_matcher",
        "--database_path", str(db_path),
    ]
    if use_gpu:
        cmd += ["--SiftMatching.use_gpu", gpu_flag]
    run_command(cmd)

    # 3. Incremental SfM Mapper
    run_command([
        "colmap", "mapper",
        "--database_path", str(db_path),
        "--image_path", str(raw_dir),
        "--output_path", str(sparse_dir),
    ])


def align_with_camera_positions(sparse_dir, positions_file):
    """Register the sparse model to camera centres in projected metres."""
    print("\n=== Camera Position Alignment ===")

    model_dir = sparse_dir / "0"
    aligned_dir = sparse_dir / "aligned"
    aligned_dir.mkdir(parents=True, exist_ok=True)

    if positions_file is None:
        print("WARNING: No camera positions provided. Model is in ARBITRARY coordinates.")
        print("         All downstream measurements will be UNSCALED and UNGEOREFERENCED.")
        print("         Skipping alignment — copying unaligned model as-is.")
        # Copy unaligned model so downstream steps have a consistent path
        run_command([
            "cp", "-r", str(model_dir) + "/.", str(aligned_dir)
        ])
        return aligned_dir

    run_command([
        "colmap", "model_aligner",
        "--input_path", str(model_dir),
        "--output_path", str(aligned_dir),
        "--ref_images_path", str(positions_file),
        "--ref_is_gps", "0",
        "--alignment_type", "custom",
        "--alignment_max_error", "3.0",  # Camera centre residual in metres
    ])

    print(f"Aligned model written to {aligned_dir}")
    return aligned_dir


def run_undistortion(raw_dir, aligned_model_dir, dense_dir):
    """Undistort images using the aligned sparse model, preparing for dense reconstruction."""
    print("\n=== Image Undistortion ===")
    run_command([
        "colmap", "image_undistorter",
        "--image_path", str(raw_dir),
        "--input_path", str(aligned_model_dir),
        "--output_path", str(dense_dir),
        "--output_type", "COLMAP",
        "--max_image_size", "2000",
    ])


def run_openmvs_dense(dense_dir):
    """
    Run OpenMVS dense reconstruction pipeline.
    Requires: InterfaceCOLMAP, DensifyPointCloud, ReconstructMesh, RefineMesh, TextureMesh
    """
    print("\n=== OpenMVS Dense Reconstruction ===")

    has_openmvs = check_tool_exists("InterfaceCOLMAP")
    if not has_openmvs:
        print("WARNING: OpenMVS binaries not found on PATH.")
        print("         Dense reconstruction will be skipped.")
        print("         Install OpenMVS and re-run to produce dense point cloud, mesh, and DEM.")
        return False

    mvs_workspace = dense_dir / "scene.mvs"

    # Convert COLMAP format → OpenMVS format
    run_command([
        "InterfaceCOLMAP",
        "-i", str(dense_dir),
        "-o", str(mvs_workspace),
    ], cwd=str(dense_dir))

    # Densify point cloud
    run_command([
        "DensifyPointCloud",
        "scene.mvs",
    ], cwd=str(dense_dir))

    # Reconstruct mesh from dense cloud
    run_command([
        "ReconstructMesh",
        "scene_dense.mvs",
    ], cwd=str(dense_dir))

    # Refine mesh
    run_command([
        "RefineMesh",
        "-i", "scene_dense.mvs",
        "-m", "scene_dense_mesh.ply",
    ], cwd=str(dense_dir))

    # Texture mesh (useful for orthomosaic generation)
    run_command([
        "TextureMesh",
        "-i", "scene_dense.mvs",
        "-m", "scene_dense_refine.ply",
    ], cwd=str(dense_dir))

    return True


def generate_dem_from_mesh(dense_dir, dem_output_path, resolution=0.1, crs=None):
    """
    Rasterize the dense mesh or point cloud into a Digital Elevation Model (GeoTIFF).

    This uses GDAL's gdal_grid or, if the dense cloud is in PLY/XYZ format,
    converts it to a raster via scipy interpolation.

    Args:
        dense_dir: Directory containing OpenMVS outputs
        dem_output_path: Output path for the DEM GeoTIFF
        resolution: Ground sample distance in meters per pixel
    """
    print("\n=== DEM Generation from Dense Point Cloud ===")

    import rasterio
    from rasterio.transform import from_origin
    from scipy.interpolate import griddata

    # Try to find the dense point cloud
    dense_ply = dense_dir / "scene_dense.ply"
    dense_xyz = dense_dir / "scene_dense.xyz"

    points = None

    if dense_ply.exists():
        print(f"Loading dense point cloud from {dense_ply}")
        try:
            import trimesh
            mesh = trimesh.load(str(dense_ply))
            if hasattr(mesh, 'vertices'):
                points = np.array(mesh.vertices)
            else:
                print("WARNING: Could not extract vertices from PLY file.")
        except Exception as e:
            print(f"WARNING: Failed to load PLY: {e}")

    if points is None and dense_xyz.exists():
        print(f"Loading dense point cloud from {dense_xyz}")
        try:
            points = np.loadtxt(str(dense_xyz), usecols=(0, 1, 2))
        except Exception as e:
            print(f"WARNING: Failed to load XYZ: {e}")

    if points is None:
        # Fall back: try to load the sparse reconstruction points
        sparse_bin = dense_dir / "sparse" / "points3D.bin"
        if sparse_bin.exists():
            print(f"WARNING: No dense cloud found. Falling back to sparse points from {sparse_bin}")
            print("         DEM quality will be significantly degraded.")
            points = _load_colmap_points3d_bin(sparse_bin)

    if points is None:
        print("ERROR: No point cloud found to generate DEM. Skipping.")
        return None

    print(f"  Point cloud has {len(points)} points.")

    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # Compute bounding box
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()

    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("DEM resolution must be finite and positive.")

    # Create grid
    nx = int(np.ceil((x_max - x_min) / resolution))
    ny = int(np.ceil((y_max - y_min) / resolution))
    nx = max(nx, 1)
    ny = max(ny, 1)

    print(f"  Rasterizing to {nx} x {ny} grid (resolution={resolution}m)")

    transform = from_origin(x_min, y_max, resolution, resolution)
    xi = x_min + (np.arange(nx) + 0.5) * resolution
    yi = y_max - (np.arange(ny) + 0.5) * resolution
    xi_grid, yi_grid = np.meshgrid(xi, yi)

    # Interpolate elevation values onto the grid
    z_grid = griddata(
        (x, y), z,
        (xi_grid, yi_grid),
        method='linear',
        fill_value=np.nan
    )

    # Write as GeoTIFF
    with rasterio.open(
        str(dem_output_path),
        'w',
        driver='GTiff',
        height=ny,
        width=nx,
        count=1,
        dtype='float32',
        crs=crs,
        transform=transform,
        nodata=np.nan,
    ) as dst:
        dst.write(z_grid.astype(np.float32), 1)

    print(f"  DEM saved to {dem_output_path}")
    return dem_output_path


def _load_colmap_points3d_bin(path):
    """
    Read COLMAP's points3D.bin binary format.
    Returns Nx3 numpy array of [X, Y, Z] coordinates.
    """
    import struct

    points = []
    with open(path, 'rb') as f:
        num_points = struct.unpack('<Q', f.read(8))[0]
        for _ in range(num_points):
            # point3D_id (8), xyz (3*8=24), rgb (3*1=3), error (8)
            data = f.read(8 + 24 + 3 + 8)
            if len(data) < 43:
                break
            point3d_id = struct.unpack('<Q', data[:8])[0]
            xyz = struct.unpack('<ddd', data[8:32])
            points.append(xyz)

            # Read and skip the track (variable length)
            track_len_data = f.read(8)
            if len(track_len_data) < 8:
                break
            track_length = struct.unpack('<Q', track_len_data)[0]
            # Each track element: image_id (4) + point2D_idx (4) = 8 bytes
            f.read(track_length * 8)

    return np.array(points) if points else None


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: Photogrammetry Reconstruction Pipeline"
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to config file")
    parser.add_argument("--survey_date", required=True,
                        help="Date of survey to process (e.g., 2019-01-01)")
    parser.add_argument("--gcp_file", default=None,
                        help="Legacy option for ground targets. Ground-target alignment is unsupported.")
    parser.add_argument("--camera-positions", type=Path,
                        help="Surveyed camera centres, one image_name X Y Z per line")
    parser.add_argument("--survey-crs", help="Projected metre CRS of camera centres, e.g. EPSG:32643")
    parser.add_argument("--dem_resolution", type=float, default=0.1,
                        help="DEM ground sample distance in meters (default: 0.1)")
    args = parser.parse_args()
    if args.gcp_file:
        parser.error("Ground-target observations cannot be passed to COLMAP model_aligner. "
                     "Use --camera-positions with surveyed camera centres.")
    if bool(args.camera_positions) != bool(args.survey_crs):
        parser.error("--camera-positions and --survey-crs must be supplied together.")
    crs = None
    if args.camera_positions:
        from rasterio.crs import CRS
        if not args.camera_positions.is_file():
            parser.error("Camera positions file does not exist.")
        crs = CRS.from_user_input(args.survey_crs)
        if not crs.is_projected or crs.linear_units_factor[1] != 1.0:
            parser.error("--survey-crs must be projected with metre units.")

    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    raw_dir = Path(config['paths']['raw_imagery_dir']).resolve() / args.survey_date
    proc_dir = Path(config['paths']['processed_dir']).resolve() / args.survey_date

    sparse_dir = proc_dir / "sparse"
    dense_dir = proc_dir / "dense"
    mesh_dir = proc_dir / "mesh"
    dem_dir = proc_dir / "dem"

    # Create output directories
    for d in [sparse_dir, dense_dir, mesh_dir, dem_dir]:
        d.mkdir(parents=True, exist_ok=True)

    db_path = sparse_dir / "database.db"

    # Check for GPU support
    use_gpu = detect_gpu()
    print(f"GPU detected: {use_gpu}")

    # === Step 1: COLMAP Sparse Reconstruction ===
    run_colmap_sparse(raw_dir, sparse_dir, db_path, use_gpu)

    # === Step 2: GCP Alignment ===
    aligned_model_dir = align_with_camera_positions(sparse_dir, args.camera_positions)

    # === Step 3: Undistort Images ===
    run_undistortion(raw_dir, aligned_model_dir, dense_dir)

    # === Step 4: OpenMVS Dense Reconstruction ===
    dense_success = run_openmvs_dense(dense_dir)

    # === Step 5: Generate DEM ===
    dem_path = dem_dir / "dem.tif"
    generate_dem_from_mesh(dense_dir, dem_path, resolution=args.dem_resolution, crs=crs)

    # === Summary ===
    print("\n" + "=" * 60)
    print("Phase 1 Complete")
    print("=" * 60)
    print(f"  Sparse model:    {aligned_model_dir}")
    print(f"  Dense workspace: {dense_dir}")
    print(f"  DEM:             {dem_path}")
    if not dense_success:
        print("\n  ⚠ OpenMVS was not available. Dense reconstruction skipped.")
        print("    DEM was generated from sparse points (low quality).")
        print("    Install OpenMVS and re-run for production-quality results.")
    if not args.camera_positions:
        print("\n  ⚠ No camera positions provided. Model is UNGEOREFERENCED.")
        print("    All measurements are in arbitrary model units.")
        print("    Provide --camera-positions and --survey-crs for registration.")
    print()


if __name__ == "__main__":
    main()
