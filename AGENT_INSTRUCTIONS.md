# Agent Instructions: DGMS Haul-Road Compliance Pipeline

## What This Repository Is

An automated pipeline that takes drone imagery of an opencast mine and flags
haul-road safety violations against Indian DGMS (Directorate General of Mines
Safety) norms. This is a **metrology pipeline** — geometric accuracy matters
more than visual fidelity.

The pipeline has 6 phases. Phases 1–5 use classical photogrammetry and
rule-based analysis. Phase 6 (Gaussian Splatting) is optional and for
visualization only.

---

## Quick Start (Ubuntu + CUDA)

```bash
# 1. Install system dependencies
sudo apt install colmap          # Must be CUDA-enabled build
# Install OpenMVS from source or binary: InterfaceCOLMAP, DensifyPointCloud,
# ReconstructMesh, RefineMesh, TextureMesh must all be on PATH.
sudo apt install postgresql postgis

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Place drone images
mkdir -p data/raw_imagery/2024-05-10/
# Copy your own geotagged JPEGs/TIFFs into the above directory.
# IF YOU DO NOT HAVE IMAGES YET, download a small sample dataset (e.g., ODM Brighton Beach) for testing:
# wget https://github.com/OpenDroneMap/odm_data_brighton/archive/refs/heads/master.zip
# unzip master.zip && mv odm_data_brighton-master/images/* data/raw_imagery/2024-05-10/
# rm -rf master.zip odm_data_brighton-master

# 4. Run the pipeline
python3 pipeline_phase1.py --survey_date 2024-05-10 --gcp_file gcps.txt --dem_resolution 0.1
python3 pipeline_phase2.py --dem data/processed/2024-05-10/dem/dem.tif
python3 pipeline_phase3.py --dem data/processed/2024-05-10/dem/dem.tif --road_mask road_mask.tif
python3 pipeline_phase4.py --flags_file flags_report.json --survey_epoch 2024-05-10 --db_url "postgresql://user:pass@localhost:5432/dgms"
python3 pipeline_phase5.py --dem_current data/processed/2024-05-10/dem/dem.tif --dem_previous data/processed/2024-04-10/dem/dem.tif --point_cloud data/processed/2024-05-10/dense/scene_dense.ply
```

---

## Phase-by-Phase Details

### Phase 1: Photogrammetry (`pipeline_phase1.py`)

**What it does:**
1. COLMAP sparse reconstruction (feature extraction, matching, SfM)
2. GCP alignment via `colmap model_aligner` (if `--gcp_file` provided)
3. Image undistortion
4. OpenMVS dense reconstruction (point cloud, mesh, refinement)
5. DEM generation from dense point cloud via scipy griddata interpolation

**GPU auto-detection:** The script detects whether COLMAP was compiled with
CUDA and adds `--SiftExtraction.use_gpu 1` automatically.

**GCP file format** (one line per point):
```
X Y Z image_name pixel_x pixel_y
```
Where X, Y, Z are real-world coordinates (e.g., UTM easting, northing, elevation).

**If OpenMVS is not installed:** The script warns and falls back to generating
a DEM from the sparse point cloud (lower quality but functional).

**Critical output:** `data/processed/<date>/dem/dem.tif` — this is what all
downstream phases consume.

---

### Phase 2: DGMS Rule Engine (`pipeline_phase2.py`)

**What it does:**
1. Segments haul roads from the DEM via slope thresholding + morphological cleanup
2. Extracts road centerline via skeletonization → NetworkX graph → longest path
3. Samples perpendicular cross-sections at configurable intervals (default 10m)
4. Measures road width, gradient, berm heights, and sight distance at each station
5. Checks all measurements against DGMS thresholds from `config.yaml`

**Outputs:**
- `flags_report.json`: all violations with coordinates, measured values, thresholds
- `road_mask.tif`: binary road segmentation
- `centerline.geojson`: extracted centerline

**Checks implemented:**
- Haul road width (Reg. 101 CMR 2017)
- Gradient (general + ramp exception)
- Berm height (both sides)
- Corner visibility / sight distance

---

### Phase 3: Hydrology (`pipeline_phase3.py`)

**What it does:**
1. Depression filling (priority-flood, auto-switches to fast mode for large DEMs)
2. D8 flow direction and topological-sort flow accumulation
3. Ponding zone identification (filled − original DEM), intersected with road mask
4. Risk ranking by volume × catchment area

**Outputs:**
- `ponding_risk_map.tif`: depth of ponding on road surface
- `ponding_report.json`: ranked list of ponding zones

**For large DEMs:** Use `--fast` flag or the script auto-switches. For
production quality, install WhiteboxTools (`pip install whitebox`) and replace
the `fill_depressions` function body with `wbt.fill_depressions()`.

---

### Phase 4: Storage/Audit (`pipeline_phase4.py`)

**What it does:**
- Creates PostGIS schema for compliance flags
- Ingests Phase 2 JSON output into PostgreSQL with geometry

**Requires:** A running PostgreSQL instance with PostGIS extension.

---

### Phase 5: Slope & Volume (`pipeline_phase5.py`)

**What it does:**
1. DEM differencing between survey epochs → cut/fill/net volumes + change map
2. RANSAC plane fitting on spatial grid of the dense point cloud
3. Face angle compliance checking against bench face and dump slope limits

**Outputs:**
- `phase5_report.json`: volumetric change stats + slope violations
- `*_change_map.tif`: elevation difference raster

---

### Phase 6: Gaussian Splatting (Optional, CUDA-only)

**Not implemented in this repo.** When requested, use
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting).

**Rules:**
- Tile the site spatially; each tile's Gaussian budget must fit in ~7GB VRAM
- Train tiles in parallel across available GPUs
- **Never use splatting for compliance measurements** — it is for visual overlay only

---

## Configuration (`config.yaml`)

All DGMS thresholds are in `config.yaml` with inline comments referencing the
relevant regulation. Key parameters:

| Parameter | Default | Regulation |
|-----------|---------|------------|
| `haul_road.largest_vehicle_width_m` | 5.5 | Reg. 101 CMR 2017 |
| `gradient.max_general` | 0.0625 (1 in 16) | Reg. 101 CMR 2017 |
| `gradient.max_ramp` | 0.10 (1 in 10) | Reg. 101 CMR 2017 |
| `berm.height_min_multiplier_of_tyre_diameter` | 1.0 | Reg. 101 CMR 2017 |
| `slope_angles.bench_face_max_deg` | 60 | DGMS Technical Circular |

---

## Hardware Requirements

| Phase | CPU | GPU | Notes |
|-------|-----|-----|-------|
| 1 (COLMAP+OpenMVS) | ✅ | ✅ Recommended | GPU dramatically speeds up feature matching and dense MVS |
| 2–5 | ✅ | Not needed | Pure Python/numpy |
| 6 (Splatting) | ❌ | ✅ Required | CUDA only, no Metal/CPU fallback |

**Target hardware:** 2x GTX 1080 (8GB) + 1x RTX 3070 (8GB), no NVLink.
