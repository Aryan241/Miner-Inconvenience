# DGMS Compliance Pipeline - Documentation & Setup Guide

This document outlines the architecture, environment setup, and recent modifications made to the Miner-Inconvenience pipeline and dashboard.

## Reproduce the synthetic mine demo

From the repository root, run these commands in a Python environment with the dependencies from `requirements.txt` installed.

```sh
python -m mine_twin.mine_demo output/mine-demo
python -m unittest discover -v
```

To produce a shareable ZIP alongside the demo, add `--archive output/PS7_Mine_Monitoring_Demo_New.zip`. Use a fresh archive path. The ZIP includes the offline page, source fixtures and a walkthrough.

Open `output/mine-demo/demo_report.html` in a browser. The same directory contains the source GeoTIFFs, change GeoTIFF and machine-readable JSON report. The fixture supplies a road mask and alignment. It gives a 5% longitudinal grade, 6 m³ of cut, 12 m³ of fill and 50 m³ of terrain depression volume. Select minute 10 to replay an example sump inspection alert and minute 20 to replay a missing reading.

These results establish reproducibility on generated inputs. A site pilot requires independent survey checkpoints, reviewed road boundaries, a site-approved rule set and verified operational observations.

## Gravel-mine imagery screening

The synthetic demo also accepts a single-asset sump log with `--water-log path/to/readings.csv`. Use columns `observed_min,received_min,water_level_m`, a shared elapsed-minute clock, and metres for water level. The supplied readings replay on the synthetic sump, using the demonstration threshold and freshness window. The generated JSON includes the input readings, so share the output only with recipients authorized to see that log.

Run from the repository root with the existing imagery-derived DEM.

```sh
mkdir -p output/gravel-mine-screening
python -m mine_twin.pipeline_phase3 --dem data/processed/2019-01-01/dem/dem.tif \
  --output_raster output/gravel-mine-screening/depression_depth.tif \
  --output_report output/gravel-mine-screening/report.json
```

The current DEM yields 96 candidate depressions over the whole raster. The report records the assumed flight-height scale and marks each result indeterminate. The depth raster represents elevation differences to estimated spill levels. Independent survey control is required to validate the scale and elevations.

## First site pilot after data access is approved

Start with one haul-road route, one sump and one face or dump area. Keep the original survey files, capture dates and coordinate metadata with each run.

| Request | What we do with it | Evidence for review |
| --- | --- | --- |
| Current terrain GeoTIFF, horizontal CRS, vertical datum and units, plus checkpoints withheld from the survey adjustment | Check the terrain against the independent elevations | Per-point residuals, RMSE, mean absolute error, bias and the number of points measured |
| Reviewed road mask and route centreline in the DEM grid/reference, field cross-sections, and the applicable rule source and fleet/traffic details | Sample width across the route and grade along it at agreed intervals | Width and grade differences at matched stations, missing coverage, and the rule inputs used |
| Sump location, surveyed level reference, timestamped water-level observations and any known drainage links | Map depressions for inspection and replay the observed water levels against a site-agreed inspection threshold | Terrain screening map, observation history, and examples of threshold and stale-reading behavior |
| Earlier and later survey surfaces, stable reference areas, and reviewed face or dump boundaries | Confirm alignment before comparing overlapping coverage, then review the change within the agreed area | Alignment residuals, change raster, cut/fill totals, and coverage limits |

If only source images are available, Phase 1 accepts surveyed Cartesian camera centres (`image_name X Y Z` per line) with `--camera-positions` and `--survey-crs`. Ground-target observations need their own survey-controlled processing step. A supplied, validated DEM can go straight to the analysis.

Run the elevation check with the actual horizontal reference in place of the example below. Checkpoint heights and DEM heights must already share the same vertical datum and metre units.

```sh
python -m mine_twin.validate_dem --dem pilot/current.tif --checkpoints pilot/checkpoints.csv --checkpoint-crs EPSG:32643
```

Agree the acceptable errors and minimum usable coverage with the survey and safety reviewers before evaluating performance. The current change tool compares matched grids, so prepare a common grid and verify registration on stable ground before producing pilot totals.

To compare a reviewed face or dump area, rasterize its boundary into a positive-cell GeoTIFF mask on that common grid. Phase 5 reports volumes over cells with usable heights in both surveys and records the fraction of the requested area covered.

```sh
python -m mine_twin.pipeline_phase5 --dem_previous pilot/earlier.tif --dem_current pilot/current.tif \
  --area-mask pilot/dump_mask.tif --change-output pilot/dump_change.tif \
  --output pilot/dump_report.json
```

For one route and survey epoch, use the same centreline, chainage origin, direction, and edge convention in field measurements and Phase 2. Supply a CSV with `station_m,width_m,grade_start_m,grade_pct`. Grade is the absolute rise/run in percent over the interval from `grade_start_m` to `station_m`. Leave unavailable reference values blank. The comparison reports coverage and residuals and requires an exact interval match for grade.

```sh
python -m mine_twin.validate_roads --report pilot/road_report.json --reference pilot/road_checks.csv
```

## 1. Environment & Setup

### Disk Space Constraints (`ENOSPC`)
During the initial setup, the root partition (`/`) on `/dev/sdb6` reached 100% capacity. This prevented the installation of large dependencies like `open3d` and `streamlit`.

**Solution Implemented**:
- All operations were shifted to the `/media/manas/ubuntu` mount point (`/dev/sdb1`), which has 1.1TB of free space.
- A local Python Virtual Environment was created at `/media/manas/ubuntu/Miner-Inconvenience/venv`.
- All heavy dependencies (`open3d`, `trimesh`, `streamlit`, `rasterio`, `plotly`) were successfully installed inside this local `venv`.

**How to run the pipeline going forward**:
Always use the virtual environment's python binary:
```bash
./venv/bin/python pipeline_phaseX.py
```

---

## 2. Pipeline Overview

The prototype processes survey surfaces and supporting inputs to produce measurements and screening results for engineering review.

* **Phase 1**: Reconstructs drone imagery into 3D models and DEMs.
* **Phase 2 (Haul Roads)**: Samples width and longitudinal grade using a supplied road boundary and alignment, with terrain inference available for preliminary screening. Exports comparisons with the configured thresholds, rule provenance and measurement coverage.
* **Phase 3 (Drainage Screening)**: Estimates terrain depression depths relative to spill levels and flags locations for review. Storm-specific water levels require drainage and hydraulic inputs.
* **Phase 4 (Database Audit)**: Imports Phase 2 comparison records into PostGIS and transforms their locations to WGS84.
* **Phase 5 (Face and Dump Geometry)**: Reports slope candidates for review. Computes cut and fill between aligned surfaces over their shared coverage, optionally within an area mask.
* **Phase 6 (Gaussian Splatting)**: (Pending/Future) High-fidelity 3D rendering of the mine.

---

## 3. The Dashboard (`dashboard.py`)

The dashboard is a Streamlit web application designed as the end-user interface for the Mine Manager. It reads the generated `*_report.json` files and visualizes the results.

**Recent Visualization Upgrades**:
Initially, the dashboard only showed raw text tables. It was upgraded to include rich 2D and 3D visual plotting:

1. **Tab 1: Haul Road Violations**
   - **Visualization**: 2D Topographic Raster Map.
   - **How it works**: Displays the reported measurements, comparison status, coverage and flagged locations on the terrain map.

2. **Tab 2: Hydrology & Ponding**
   - **Visualization**: 2D Heatmap.
   - **How it works**: Opens the linked GeoTIFF and displays terrain depression depths across the assessed area.

3. **Tab 3: Slopes & Volumes**
   - **Visualization**: 3D Cartesian Scatterplot.
   - **How it works**: Shows the centroids of slope candidates when 3D coordinates are available, alongside survey-change totals and coverage.

**How to start the dashboard**:
```bash
./venv/bin/python -m streamlit run mine_twin/dashboard.py
```
