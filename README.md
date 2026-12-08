# Mine digital twin prototype

Open [the synthetic demonstration](output/mine-demo/demo_report.html) to explore road measurements, sump readings and survey change. The [gravel-mine screening report](output/gravel-mine-screening/report.json) contains results from imagery-derived terrain with assumed scale.

The [Centralia road identification demo](output/centralia/road-review.html) shows inferred centrelines, the photo-traced references, and false detections on background terrain. To reproduce the route benchmark with the local Centralia rasters and U-Net checkpoints, run `python -m mine_twin.centralia_route_validation` from the project root.

To regenerate the compact road review layer with the local Centralia proof-of-concept inputs and PyTorch installed:

```sh
python -m mine_twin.pipeline_phase2 \
  --dem data/centralia/combined_dem.tif --ortho data/centralia/photo.tif \
  --road-model output/centralia/site-calibrated/centralia_unet.pth \
  --candidate-secondary-model output/centralia/dark_road_adapted.pth \
  --candidate-routes-out output/centralia/refined_candidates_compact.geojson \
  --candidate-overlap-m 2 \
  --output output/centralia/refined_phase2.json \
  --road_mask_out output/centralia/refined_mask.tif \
  --centerline_out output/centralia/refined_centerline.geojson
python -m mine_twin.centralia_export_validation
```

The second command measures how much of each photo-traced reference lies within 5 m of the exported candidate routes. The two-pass settings and overlap distance were selected on Centralia. Mine staff still need to confirm haul-truck use and usable road edges.

On Centralia-like 0.6 m grids, optionally add `--candidate-dark-contrast` to the two-model command. This exports locally dark strips near the predicted road mask, identified by the `dark_contrast` method in the GeoJSON. The threshold was selected on Centralia for photo review. Shadows and other dark features can produce detections.

For a targeted retry, add `--candidate-dark-area suspected_gap.geojson` with one or more WGS84 polygons drawn around the suspected gaps. The polygons limit the contrast pass to DEM cells inside the selected area.

If the retry appends candidates to an already reviewed layer, carry the prior photo decisions into the expanded export:

```sh
python -m mine_twin.carry_route_reviews original.geojson expanded.geojson \
  decisions.csv expanded-decisions.csv
```

This verifies the original layer and candidate geometries before copying decisions. Added routes start as unreviewed.

For a fully reviewed test area, use the metric validator with WGS84 GeoJSON centrelines and review polygons. Include all target roads in that area. An empty reference collection represents a reviewed area with no target roads.

```sh
python -m mine_twin.validate_road_candidates candidates.geojson reference.geojson \
  reviewed_area.geojson validation.json --metric-crs EPSG:6339 --tolerance-m 5
```

Use the site's local projected metre CRS and select a tolerance before evaluation, based on survey accuracy and road spacing. The report gives missed reference length and unsupported predicted length inside the review polygons. Nearby parallel lines can match, so the scores measure spatial agreement and should be read alongside the map.

For a dark road that the automatic detector misses, mark two or more ordered points down the middle of the visible road in GIS. The experimental guided tracer follows locally dark image features near the marked line. Use a crop at a similar resolution to the Centralia example (0.6 m per pixel).

```sh
python -m mine_twin.guide_dark_road output/centralia/dark-crop-run/dem.tif \
  data/centralia/photo.tif guided.geojson \
  --click 511843.095 5178919.572 --click 511905.700 5178911.366 \
  --click 511973.437 5178910.340 --simplify-m 0.3
```

The optional simplification removes vertices between clicks when the resulting line stays in the valid search area. Review the line in GIS before using it. Shadows, dark shoulders and vehicles can pull it away from the road centre.

After checking the guided line against the imagery, preview its grade using the same DEM:

```sh
python -m mine_twin.profile_reviewed_route guided.geojson \
  output/centralia/dark-crop-run/dem.tif guided-grade.csv --rank 1 --confirm-photo-review
```

The grade CSV records the manual photo review and labels the measurements as terrain screening.

For an RGB transfer check, run `python -m mine_twin.mine_road_transfer` with the local copy of [OMRoadNet Figure 5](https://www.mdpi.com/2076-3417/15/12/6823) at `data/road-benchmark/figure5.png`. It evaluates the frozen Centralia models against the five published masks at three input sizes. The figure crops lack georeferencing and elevation data, so the output measures pixel overlap and reference-centreline coverage. Results are written to `output/road-benchmark/omroadnet_transfer.csv`, with a visual comparison at the original figure size.

Run `python -m mine_twin.mine_road_calibration` to compare a lightweight RGB detector trained on one labeled panel or four, always holding out the panel it predicts. Its CSV lists the exact training panels and reports mask overlap and centreline agreement within three pixels on the 224-pixel grid. These illustrative panels cannot establish site-wide accuracy.

To sample a preliminary terrain grade along a candidate, mark it **Follows a visible road** in the review map and download the decisions CSV. Replace the CSV path and route number in this command with your selection:

```sh
python -m mine_twin.profile_reviewed_route \
  output/centralia/refined_candidates_compact.geojson path/to/centralia-route-review.csv \
  data/centralia/combined_dem.tif output/centralia/route-6-grade.csv --rank 6
```

The profile records elevations and absolute grades at 10 m station intervals by default. Missing terrain breaks grade intervals. Photo review confirms visible geometry only. Field survey and haul-use evidence are needed for a site compliance assessment.

Run `python -m mine_twin.centralia_reviewed_measurements` to reproduce the [southern corridor measurement example](output/centralia/reviewed-measurements/measurements.png). It uses photo-traced edges and a supplied alignment to measure cross-sections and grades. The [width comparison](output/centralia/reviewed-measurements/measurements.csv) checks raster sampling against the same edges in vector form. It does not establish field accuracy.

When the mine provides GeoJSON line tracks from known haul trucks, compare them with the candidate layer using `python -m mine_twin.compare_haul_tracks`. Supply a local metre CRS and a distance tolerance based on the track accuracy and road spacing. The output records how much of each candidate is near a supplied track. Nearby parallel roads can also match, so retain the track dates and review overlaps before assigning road use.

## Survey surface and drainage examples

The [Centralia terrain mesh](output/centralia/terrain-preview.ply) is built from the published elevation raster. Its PLY header records the projected CRS and the local origin. Repeat the export after a new survey with `python -m mine_twin.export_terrain_mesh DEM.tif terrain.ply --stride 4`.

A separate raw-image trial used photographs 025–048 from the local gravel-pit dataset. COLMAP registered all 24 downsampled images and triangulated 39,801 sparse points. The 1 m preview grid had direct point observations in 54.5% of its cells before nearby gaps were filled. The resulting [local terrain mesh](output/gravel-mine-screening/reconstruction/local_terrain.ply) uses an assumed flight height and has no map coordinates. The 0.217 px mean reprojection error describes the fit to the images. Independent survey control remains necessary to establish measurement accuracy. [COLMAP summary](output/gravel-mine-screening/reconstruction/model_summary.txt)

For video input, use FFmpeg through `python -m mine_twin.extract_video_frames flight.mp4 video-frames --interval-s 0.5`. Give COLMAP the resulting `frames/` folder and retain `frames.csv` for timestamps and source identity. Select the interval after checking useful overlap, blur and repeated viewpoints. Timestamped frames still need independently measured positions or another survey reference for georeferencing.

The video trial used a test clip assembled from the gravel-pit photos. All 24 extracted frames registered, and COLMAP triangulated 35,809 sparse points before mesh export. Actual flight footage remains to be tested. [Frame manifest](output/gravel-mine-screening/reconstruction/video_fixture/frames.csv) · [Reconstruction summary](output/gravel-mine-screening/reconstruction/video_fixture/model_summary.txt)

The [Centralia terrain screening map](output/centralia/monsoon/road_depression_map.png) shows depressions that intersect the preliminary road mask. The [screening report](output/centralia/monsoon/road_depressions.json) records the source mask, depth, area and estimated volume for inspection. The [synthetic demo](output/mine-demo/demo_report.html) replays readings to demonstrate the sump inspection workflow.

On the separate southern corridor used for the reviewed width and grade example, Priority-Flood found one candidate depression intersecting the photo-traced road. It had a maximum depth of 0.124 m below the estimated spill level. Both tests gave the same result with 15 m and 60 m of requested terrain context, clipped to the survey extent. Validate drainage outlets and culverts before interpreting ponding at the site. [Southern corridor map](output/centralia/monsoon/reviewed-road/depression_map.png) · [Context comparison](output/centralia/monsoon/reviewed-road/context_comparison.json)

The [Utah repeat-survey example](output/waste-dump/change_preview.png) exercises the waste-dump change workflow on a landslide analogue. The earlier and later drone-derived DEMs were resampled to a shared 0.5 m UTM grid with `python -m mine_twin.align_survey_surfaces`. Phase 5 mapped apparent changes of at least 0.5 m over the common valid area. The threshold is illustrative. Confirm repeat-survey registration on stable ground and use a reviewed asset boundary before interpreting volumes. Inputs are from Utah Geological Survey via OpenTopography. [October 2018 survey](https://doi.org/10.5069/G9P26W70) · [June 2019 survey](https://doi.org/10.5069/G9B56GV1)

Three provisional flank patches had 95th-percentile absolute elevation differences of 0.35–0.51 m. One patch is already above the illustrative 0.5 m cutoff. The patches were selected from terrain appearance and need independent stability checks. [Registration check](output/waste-dump/registration_check.json) · [Threshold sensitivity](output/waste-dump/threshold_sensitivity.csv)

The [repeat-survey terrain viewer](output/waste-dump/terrain_review.html) switches between the two Utah survey epochs in a shared metre coordinate frame. Export comparable meshes with the same projected grid and `--origin X Y Z`. Use the apparent-change map to inspect overlapping coverage and the registration checks to interpret differences.

The Centralia slope example maps unclassified steep terrain for photo review. Run Phase 5 with `--dem_current DEM.tif --dem_slopes --face-output steep_areas.geojson` to export the candidate boundaries and slope summaries. The polygons follow the survey grid. A mine plan or a reviewer must identify the working faces and dumps. [Review map](output/centralia/steep_area_review.png) · [GIS layer](output/centralia/steep_areas.geojson)

Use `python -m mine_twin.profile_face DEM.tif transect.geojson profile-directory` with a straight WGS84 toe-to-crest line to inspect one section. Missing elevation samples leave rise and angle unreported. The Centralia example uses illustrative endpoints selected from the image and terrain. [Section plot](output/centralia/face-example/profile.png) · [Sampled profile](output/centralia/face-example/profile.csv)

## Project layout

| Location | Contents |
| --- | --- |
| mine_twin/ and config/ | Pipeline stages, dashboard, validation tools and demo entry point |
| docs/ | [Pipeline guide](docs/PIPELINE_DOCUMENTATION.md), [pilot methodology](docs/PS7_METHODOLOGY.txt) and background documents |
| tests/ | Automated regression tests |
| data/ | Local raw imagery and processed survey inputs |
| output/ | Current reports, reviewer ZIP and meeting deliverables |
| archive/ | Earlier presentation drafts and smoke-test files, including the dashboard's example inputs |

## Run from the project root

With the project environment activated:

```sh
python -m unittest discover
python -m mine_twin.mine_demo output/mine-demo
python -m streamlit run mine_twin/dashboard.py
```
