"""Generate a reproducible synthetic mine report using the measurement pipeline."""

import argparse
import csv
from html import escape
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString

from mine_twin.pipeline_phase2 import DGMSRuleEngine, generate_flags, sample_cross_sections
from mine_twin.pipeline_phase3 import fill_depressions
from mine_twin.pipeline_phase5 import compute_volumetric_change
from mine_twin.provenance import Provenance

DEMO_FILES = (
    "demo_report.html", "demo_report.json", "earlier.tif", "later.tif",
    "later_change_map.tif", "stable_mask.tif", "road_mask.tif",
    "road_alignment.geojson", "example_rules.yaml", "synthetic_road_reference.csv",
)


def package_demo(directory, destination):
    """Package the generated demo and its walkthrough."""
    report = json.loads((directory / "demo_report.json").read_text(encoding="utf-8"))
    if report["sump"]["source_label"] != "Simulated readings":
        raise ValueError("The reviewer archive uses the simulated sump replay.")
    with zipfile.ZipFile(destination, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in DEMO_FILES:
            archive.write(directory / name, name)
        archive.write(Path(__file__).resolve().parents[1] / "docs" / "PS7_METHODOLOGY.txt", "PS7_METHODOLOGY.txt")
        archive.writestr("START_HERE.txt", (
            "PS7 mine monitoring proof of concept\n\n"
            "Extract the archive and open demo_report.html in a browser.\n"
            "Read PS7_METHODOLOGY.txt for the methods, evidence and pilot inputs.\n"
            "Follow the five road stations, example threshold comparison and survey change.\n"
            "Replay minute 10 for the example alert, minute 12 for a late reading,\n"
            "and minute 20 for a stale reading.\n\n"
            "To rerun Phase 2 from the source repository, supply later.tif as --dem,\n"
            "road_mask.tif as --road_mask_in, road_alignment.geojson as --road_centerline,\n"
            "and example_rules.yaml as --config. Write outputs to a separate directory.\n\n"
            "Run validate_roads.py with that report as --report and\n"
            "synthetic_road_reference.csv as --reference. Expect five matched widths,\n"
            "four matched grade intervals and zero error on these generated inputs.\n\n"
            "The surveys and sump readings are synthetic. Field assessment requires\n"
            "independent survey evidence and site-approved rules.\n"
        ))


def read_water_log(path):
    """Read one asset's water levels on a shared elapsed-minute clock."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = ("observed_min", "received_min", "water_level_m")
        if not set(fields).issubset(reader.fieldnames or []):
            raise ValueError("Water log needs observed_min,received_min,water_level_m columns.")
        readings = []
        for row in reader:
            try:
                values = [float(row[key]) for key in fields]
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid water reading at line {reader.line_num}.") from error
            observed, received, level = values
            if not all(map(math.isfinite, values)) or not (0 <= observed <= received and level >= 0):
                raise ValueError(f"Invalid water reading at line {reader.line_num}.")
            readings.append(dict(zip(fields, values)))
    if not readings:
        raise ValueError("Water log has no readings.")
    return readings


def replay_water_levels(observations, minutes, max_age_min):
    """Replay readings by arrival time, retaining the newest observation."""
    pending = iter(sorted(observations, key=lambda row: row["received_min"]))
    incoming = next(pending, None)
    latest = None
    ignored = 0
    for minute in sorted(minutes):
        while incoming is not None and incoming["received_min"] <= minute:
            if latest is None or incoming["observed_min"] > latest["observed_min"]:
                latest = incoming
            else:
                ignored += 1
            incoming = next(pending, None)
        fresh = latest is not None and minute - latest["observed_min"] <= max_age_min
        yield {
            "elapsed_min": minute,
            "water_level_m": latest["water_level_m"] if fresh else None,
            "last_observed_min": latest["observed_min"] if latest else None,
            "ignored_readings": ignored,
        }


def write_demo_page(path, report):
    """Write a self-contained presentation of the synthetic report."""
    rows = []
    for section in report["road_sections"]:
        width = section["width_m"]
        grade = section["gradient"]
        width_text = f"{width:.2f} m" if width is not None else "Unavailable"
        grade_text = f"{grade:.1%}" if grade is not None else "Unavailable"
        rows.append(f"<tr><td>{section['station_m']:.1f} m</td>"
                    f"<td>{width_text}</td><td>{grade_text}</td></tr>")
    example = report["road_assessment"]["example"]
    volume = report["volumetric_change"]
    stable = volume["stable_ground"]
    sump = report["sump"]
    options = "".join(
        f'<option value="{i}">{row["elapsed_min"]:.3f} min</option>'
        for i, row in enumerate(sump["observations"])
    )
    readings = json.dumps(sump["observations"])
    plan = json.dumps(report["plan"])
    threshold = sump["example_inspection_level_m"]
    path.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Synthetic mine demonstration</title>
<style>
body {{max-width: 52rem; margin: 2rem auto; padding: 0 1rem;
font: 1rem/1.55 system-ui, sans-serif; color: #182b34; background: #f6fafb}}
table {{border-collapse: collapse; width: 100%; background: white}}
th, td {{padding: .55rem; border-bottom: 1px solid #cedde2; text-align: left}}
section {{margin: 2rem 0}}
output {{display: block; margin-top: .75rem; font-weight: 600}}
canvas {{display: block; max-width: 100%; height: auto;}}
</style>
<main>
<h1>Synthetic mine demonstration</h1>
<p>Generated survey surfaces and a supplied road mask.</p>
<section><h2>Survey plan</h2>
<canvas id="plan" width="615" height="360" role="img"
 aria-label="Synthetic mine plan showing the road, five measurement stations, sump, cut and fill"></canvas>
<p>Grey: haul road · White dots: measurement stations · Blue: sump ·
Orange: cut · Green: fill. North is up. Each cell is one metre.</p></section>
<section><h2>Haul-road measurements</h2>
<table><thead><tr><th>Chainage</th><th>Sampled width</th><th>Grade from prior station</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>
<section><h2>Example width assessment</h2>
<p>At {example['station_m']:g} m chainage the measured width is {example['measured_value']:g} m.
The configured example minimum is {example['threshold']:g} m. Status: <strong>Indeterminate</strong>.</p>
<p>This run uses synthetic inputs and an unreviewed site rule. The JSON report records
the configuration fingerprint and reasons the check is indeterminate.</p></section>
<section><h2>Change between surveys</h2>
<p>Cut {volume['cut_volume_m3']:.1f} m³ · Fill {volume['fill_volume_m3']:.1f} m³ ·
Net {volume['net_volume_m3']:+.1f} m³</p>
<p>Unchanged reference area: {stable['valid_cells']} cells ·
Vertical bias {stable['bias_m']:.3f} m · RMSE {stable['rmse_m']:.3f} m</p></section>
<section><h2>Sump replay</h2>
<p>Observation source: {escape(sump['source_label'])}</p>
<p>{escape(sump['asset_id'])} · Terrain depression volume {sump['terrain_depression_volume_m3']:.1f} m³</p>
<p>Example inspection level: {threshold:.2f} m. Readings older than {sump['max_age_min']} minutes expire.</p>
<label for="minute">Replay position</label> <select id="minute">{options}</select>
<output id="state" aria-live="polite"></output></section>
<section><h2>Demo files</h2>
<ul>
<li><a href="demo_report.json">Measurements and rule evidence (JSON)</a></li>
<li><a href="earlier.tif">Earlier survey (GeoTIFF)</a></li>
<li><a href="later.tif">Later survey (GeoTIFF)</a></li>
<li><a href="later_change_map.tif">Elevation change (GeoTIFF)</a></li>
<li><a href="stable_mask.tif">Unchanged reference area (GeoTIFF)</a></li>
<li><a href="road_mask.tif">Road surface mask (GeoTIFF)</a></li>
<li><a href="road_alignment.geojson">Road centreline (survey-grid coordinates)</a></li>
<li><a href="example_rules.yaml">Example rule configuration (YAML)</a></li>
<li><a href="synthetic_road_reference.csv">Known fixture widths and grades (CSV)</a></li>
</ul></section>
</main>
<script>
const plan = {plan};
const ctx = document.getElementById("plan").getContext("2d");
const colors = ["#e8eee4", "#495966", "#2374ac", "#c36021", "#308054"];
const cell = 15;
plan.cells.forEach((row, y) => row.forEach((value, x) => {{
    ctx.fillStyle = colors[value];
    ctx.fillRect(x * cell, y * cell, cell, cell);
}}));
plan.stations.forEach(([x, y]) => {{
    ctx.beginPath();
    ctx.arc(x * cell, y * cell, 4, 0, 2 * Math.PI);
    ctx.fillStyle = "#fff";
    ctx.fill();
}});
const readings = {readings};
const minute = document.getElementById("minute");
const state = document.getElementById("state");
function renderReading() {{
    const reading = readings[Number(minute.value)];
    const level = reading.water_level_m;
    state.textContent = level === null ? "No fresh water-level reading"
        : level.toFixed(2) + " m · " + (level >= {threshold}
            ? "Example inspection threshold reached" : "Below example inspection threshold");
    if (reading.last_observed_min !== null) {{
        state.textContent += " · Last observation at minute " + reading.last_observed_min
            + " · " + reading.ignored_readings + " older or duplicate readings ignored";
    }}
}}
minute.addEventListener("change", renderReading);
renderReading();
</script></html>
""", encoding="utf-8")


def build_demo(directory, water_log=None):
    supplied = read_water_log(water_log) if water_log is not None else None
    directory.mkdir(parents=True, exist_ok=True)
    grid = from_origin(500000, 2000000, 1, 1)
    earlier = np.zeros((24, 41), dtype="float32")
    earlier[:10, :] = np.arange(41) * 0.05
    earlier[14:19, 14:19] = -2
    later = earlier.copy()
    later[12:14, 25:28] += 2
    later[20:22, 25:28] -= 1
    paths = [directory / name for name in ("earlier.tif", "later.tif")]
    for path, surface in zip(paths, (earlier, later)):
        with rasterio.open(path, "w", driver="GTiff", height=24, width=41,
                           count=1, dtype="float32", crs="EPSG:32643",
                           transform=grid) as raster:
            raster.write(surface, 1)

    stable_mask = directory / "stable_mask.tif"
    stable_cells = np.zeros(earlier.shape, dtype="uint8")
    stable_cells[10:12, 2:12] = 1
    with rasterio.open(paths[0]) as src:
        profile = src.profile.copy()
    profile.update(dtype="uint8", nodata=0)
    with rasterio.open(stable_mask, "w", **profile) as raster:
        raster.write(stable_cells, 1)

    road = np.zeros_like(later, dtype=bool)
    road[2:8, :] = True
    alignment = LineString([(500000.5, 1999995), (500040.5, 1999995)])
    with rasterio.open(directory / "road_mask.tif", "w", **profile) as raster:
        raster.write(road.astype("uint8"), 1)
    (directory / "road_alignment.geojson").write_text(
        json.dumps({"type": "LineString", "coordinates": list(alignment.coords)}) + "\n",
        encoding="utf-8",
    )
    sections = sample_cross_sections(alignment, later, road, grid)
    # Reference dimensions come from the fixture design, before measurement.
    (directory / "synthetic_road_reference.csv").write_text(
        "station_m,width_m,grade_start_m,grade_pct\n"
        "0,6,,\n10,6,0,5\n20,6,10,5\n30,6,20,5\n40,6,30,5\n",
        encoding="utf-8",
    )
    rule_file = directory / "example_rules.yaml"
    rule_file.write_bytes((Path(__file__).resolve().parents[1] / "config" / "demo_rules.yaml").read_bytes())
    engine = DGMSRuleEngine(rule_file)
    results = generate_flags(
        sections[:1], [], engine, grid, alignment, Provenance(config=engine.config),
        screening_reasons=("synthetic_inputs", "site_rule_applicability_unverified"),
    )
    example = next(row for row in results if row["violation_type"] == "haul_road_width")
    depth = fill_depressions(later) - later
    sump_depth = depth[14:19, 14:19]
    cells = np.zeros(road.shape, dtype=np.uint8)
    cells[road] = 1
    cells[14:19, 14:19] = 2
    cells[later < earlier] = 3
    cells[later > earlier] = 4
    stations = [list(~grid * tuple(section["center_xy"])) for section in sections]
    observations = [
        {"observed_min": 0, "received_min": 0, "water_level_m": 0.4},
        {"observed_min": 5, "received_min": 5, "water_level_m": 1.0},
        {"observed_min": 10, "received_min": 10, "water_level_m": 1.7},
        {"observed_min": 8, "received_min": 12, "water_level_m": 1.2},
    ]
    minutes = [0, 5, 10, 12, 20]
    max_age_min = 5
    if supplied is not None:
        observations = supplied
        arrivals = {row["received_min"] for row in supplied}
        # Include one second after each freshness window on the replay clock.
        expiries = {row["observed_min"] + max_age_min + 1 / 60 for row in supplied}
        minutes = sorted({0, *arrivals, *expiries})
    volume = compute_volumetric_change(*paths, stable_mask=stable_mask)
    for field in ("dem_epoch1", "dem_epoch2", "change_map"):
        volume[field] = Path(volume[field]).name
    volume["stable_ground"]["mask"] = stable_mask.name
    report = {
        "source": "synthetic",
        "plan": {"cells": cells.tolist(), "stations": stations},
        "road_sections": sections,
        "road_assessment": {
            "config_path": rule_file.name,
            "config_sha256": engine.config_sha256,
            "example": example,
        },
        "volumetric_change": volume,
        "sump": {
            "source_label": ("Supplied log replay on a synthetic asset"
                             if supplied is not None else "Simulated readings"),
            "asset_id": "demo-sump-01",
            "coordinates": [500016.5, 1999983.5],
            "terrain_depression_volume_m3": float(sump_depth.sum()),
            "example_inspection_level_m": 1.5,
            "raw_observations": observations,
            "max_age_min": max_age_min,
            "observations": list(replay_water_levels(observations, minutes, max_age_min)),
        },
    }
    destination = directory / "demo_report.json"
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    write_demo_page(directory / "demo_report.html", report)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_directory", type=Path)
    parser.add_argument("--water-log", type=Path, help="CSV of water-level observations to replay")
    parser.add_argument("--archive", type=Path, help="Create a new reviewer ZIP using simulated readings")
    args = parser.parse_args()
    if args.archive and args.water_log:
        parser.error("--archive packages the simulated replay. Omit --water-log.")
    if args.archive and args.archive.exists():
        parser.error("Archive already exists. Choose a new output path.")
    try:
        print(build_demo(args.output_directory, water_log=args.water_log))
        if args.archive:
            package_demo(args.output_directory, args.archive)
            print(args.archive)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Demo generation failed: {error}\n")
