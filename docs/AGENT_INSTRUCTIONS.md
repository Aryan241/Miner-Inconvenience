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
python3 -m mine_twin.pipeline_phase1 --survey_date 2024-05-10 --gcp_file gcps.txt --dem_resolution 0.1
python3 -m mine_twin.pipeline_phase2 --dem data/processed/2024-05-10/dem/dem.tif
python3 -m mine_twin.pipeline_phase3 --dem data/processed/2024-05-10/dem/dem.tif --road_mask road_mask.tif
python3 -m mine_twin.pipeline_phase4 --flags_file flags_report.json --survey_epoch 2024-05-10 --db_url "postgresql://user:pass@localhost:5432/dgms"
python3 -m mine_twin.pipeline_phase5 --dem_current data/processed/2024-05-10/dem/dem.tif --dem_previous data/processed/2024-04-10/dem/dem.tif --point_cloud data/processed/2024-05-10/dense/scene_dense.ply
```

---

## Provenance: what a run is allowed to claim

**Read this before trusting any number the pipeline prints.**

A DGMS verdict rests on two things underneath it, and when either is missing
the honest answer is neither FLAGGED nor COMPLIANT but `INDETERMINATE`:

1. **Scale.** Structure-from-motion without GCPs, RTK/PPK or geotags recovers
   shape only *up to an unknown scale factor*. Checks on an absolute LENGTH
   (width, berm height, sight distance, ponding depth, volume) are then
   unverifiable. Checks on a RATIO or ANGLE (gradient, bench face angle)
   survive untouched, because a uniform scaling leaves them unchanged.
2. **Fleet dimensions.** Three of the four haul-road rules derive their
   threshold from the client's largest vehicle. `3 x width + 5` with a guessed
   5.5 m dumper produces a 21.5 m threshold that every road is judged against.

`provenance.py` encodes this. A DEM carries a sidecar (`dem.provenance.json`)
recording how it got its scale; `config/config.yaml` carries a `provenance:` block
recording whether the fleet figures are `assumed` or `confirmed`. Every phase
reads both and stamps each result. An `INDETERMINATE` record still carries its
measurement plus `provisional_verdict` and `blocked_by`, so nothing measured is
lost and nothing unverifiable is asserted.

Scale sources, in descending order of trust:

| Source | Treated as | Notes |
|---|---|---|
| `gcp`, `rtk`, `ppk`, `known_baseline` | surveyed | All checks certifiable |
| `exif_gps`, `image_geotags` | approximate | Scale good to ~1%; screen and triage, do not certify |
| `assumed_agl`, `unknown` | none | Absolute lengths are INDETERMINATE |

**If the imagery has geotags, do not throw them away.** Converting JPEG to TIFF
strips EXIF, including GPS and focal length. That costs you both the scale and
a shared camera model, and COLMAP will solve a separate focal length per image
instead. Feed Phase 1 the original geotagged files.

---

## Building a DEM without OpenMVS (`sparse_to_dem.py`)

Phase 1 derives its DEM from the OpenMVS dense cloud. A COLMAP sparse
reconstruction can also produce a coarse terrain preview:

```bash
python3 -m mine_twin.sparse_to_dem \
    --sparse data/processed/<date>/sparse/0 \
    --out    data/processed/<date>/dem/dem.tif \
    --resolution 0.5 \
    --scale-source assumed_agl --assumed-agl 80
```

It levels the model by PCA (smallest-variance axis is up, oriented toward the
cameras), applies scale according to `--scale-source`, rasterises by median
elevation per cell, and fills only nearby gaps. The local preview has no
projected CRS. An already registered model can supply its actual projected
CRS, in which case its coordinates are preserved. Both paths write a
provenance sidecar.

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
5. Checks all measurements against DGMS thresholds from `config/config.yaml`

**Outputs:**
- `flags_report.json`: all violations with coordinates, measured values, thresholds
- `road_mask.tif`: binary road segmentation
- `centerline.geojson`: extracted centerline

**Road source is pluggable, and supplied geometry always wins.**
Slope thresholding (`slope < 8 deg`) is only the fallback. On a real pit it
cannot separate a haul road from the pit floor, a bench top or a dump platform,
because all of them are flat &mdash; on our test site it returned 11
disconnected components totalling 13 779 m2, and the skeleton of that blob is a
medial axis rather than any road. Where the client holds ground truth, use it:

```bash
--road_centerline alignment.geojson --road_buffer 15   # surveyed alignment
--road_polygons   roads.geojson                        # mine plan polygons
--road_mask_in    roads.tif                            # existing raster mask
```

A supplied centreline is used directly and skeletonisation is skipped entirely.
The report records which source was used in `road_source`.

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

**Depression filling is now Priority-Flood** (Barnes et al. 2014), a single
O(n log n) pass. It replaces two implementations that were both wrong:

- the `--fast` morphological variant reduced *algebraically* to a no-op. A 3x3
  maximum filter includes its own centre, so `local_max >= filled` everywhere,
  so `min(filled, local_max) == filled`; every iteration returned the input
  unchanged and the convergence test passed on the first pass. **It reported
  zero depressions on every DEM it ever saw.**
- the exact variant initialised correctly but relaxed cell-by-cell in pure
  Python for up to 1000 sweeps, and had not converged after nine minutes on a
  393x594 grid &mdash; which is why callers reached for the no-op instead.

On the test site the fix took the result from 0 ponding zones to 19, in two
seconds. `--fast` is retained as an alias so existing callers keep working.
Cells adjacent to nodata are treated as outlets, not dams: a hole in the DEM
means "unknown", not "wall".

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

**Slope angles without a dense cloud:** pass `--dem_slopes` with
`--dem_current` to measure face angles from the DEM surface gradient instead of
RANSAC plane-fitting a point cloud that may not exist. Coarser &mdash; a 0.5 m
grid smooths the crest and toe of a face &mdash; but it is real measured
geometry, it needs no OpenMVS build, and because an angle is invariant under
uniform scaling it stays **certifiable even when the model's scale was never
surveyed**. Faces are reported against both the 60 deg bench and 28 deg dump
limits and labelled `unclassified`, since geometry alone cannot tell a cut
bench from a spoil pile.

**Volumetric change needs two survey epochs.** With one it is skipped, not
faked.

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

## Configuration (`config/config.yaml`)

All DGMS thresholds are in `config/config.yaml` with inline comments referencing the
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
