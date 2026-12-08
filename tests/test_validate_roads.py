import contextlib
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio

from mine_twin.mine_demo import build_demo
from mine_twin.pipeline_phase2 import DGMSRuleEngine, generate_flags, main as measure
from mine_twin.provenance import Provenance
from mine_twin.validate_roads import compare_road, main as validate


class RoadBenchmarkTest(unittest.TestCase):
    def test_width_rule_uses_configured_arrangement_and_source(self):
        engine = DGMSRuleEngine("config/demo_rules.yaml")
        engine.rules["haul_road"].update(formula="one_way", source="Example reviewed order")
        result = engine.check_width(10)
        self.assertEqual(result["threshold"], 10.5)
        self.assertFalse(result["compliant"])
        self.assertEqual(result["clause"], "Example reviewed order")
        engine.rules["haul_road"]["formula"] = "misspelled"
        with self.assertRaisesRegex(ValueError, "Unknown haul-road width formula"):
            engine.check_width(10)

    def test_evaluated_grade_is_retained_when_within_threshold(self):
        engine = DGMSRuleEngine("config/config.yaml")
        provenance = Provenance(config=engine.config)
        section = {
            "station_m": 10, "center_xy": (0, 0), "width_m": None,
            "gradient": 0.05, "left_berm_height_m": 0, "right_berm_height_m": 0,
        }
        rows = generate_flags([section], [], engine, None, None, provenance)
        grade = next(row for row in rows if row["violation_type"] == "gradient")
        self.assertEqual(grade["status"], "COMPLIANT")
        self.assertEqual(grade["measured_value"], 0.05)

    def test_legacy_grade_without_recorded_interval_is_unverified(self):
        report = {"cross_sections": [
            {"station_m": 0}, {"station_m": 10, "gradient": 0.05},
        ]}
        reference = [{"station_m": 10, "width_m": "", "grade_start_m": 0, "grade_pct": 5}]
        result = compare_road(report, reference)
        self.assertEqual(result["stations"][0]["grade_pct"]["status"], "interval_unverified")
        self.assertEqual(result["summary"]["grade_pct"]["matched_count"], 0)

    def test_phase2_report_to_reference_comparison(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            build_demo(root)
            dem = root / "later.tif"
            mask = root / "mask.tif"
            with rasterio.open(dem) as src:
                profile = src.profile.copy()
                cells = np.zeros(src.shape, dtype="uint8")
            cells[2:8, :] = 1
            profile.update(dtype="uint8", nodata=0)
            with rasterio.open(mask, "w", **profile) as dst:
                dst.write(cells, 1)
            alignment = root / "alignment.geojson"
            alignment.write_text(json.dumps({
                "type": "LineString",
                "coordinates": [[500000.5, 1999995], [500040.5, 1999995]],
            }))
            report = root / "road_report.json"
            measurement_args = [
                "phase2", "--dem", str(dem), "--road_mask_in", str(mask),
                "--road_centerline", str(alignment), "--output", str(report),
                "--road_mask_out", str(root / "map.tif"),
                "--centerline_out", str(root / "used.geojson"),
            ]
            with patch("sys.argv", measurement_args):
                measure()
            exported = json.loads(report.read_text())
            self.assertEqual(exported["rule_configuration"]["sha256"],
                             hashlib.sha256(Path("config/config.yaml").read_bytes()).hexdigest())
            self.assertIn("site_rule_applicability_unverified",
                          exported["provenance"]["screening_reasons"])
            self.assertTrue(all(row["status"] == "INDETERMINATE" for row in exported["results"]))
            intervals = [(row["grade_start_m"], row["station_m"])
                         for row in exported["results"] if row["violation_type"] == "gradient"]
            self.assertEqual(intervals, [(0, 10), (10, 20), (20, 30), (30, 40)])
            coverage = exported["measurement_coverage"]
            self.assertEqual(coverage["width"], {"measured": 5, "unmeasured_stations_m": []})
            self.assertEqual(coverage["grade"], {"measured": 4, "unmeasured_end_stations_m": []})
            reference = root / "checks.csv"
            reference.write_text(
                "station_m,width_m,grade_start_m,grade_pct\n"
                "10,6,0,5\n20,6,0,5\n50,6,40,5\n"
            )
            stdout = io.StringIO()
            with patch("sys.argv", [
                "validate_roads", "--report", str(report), "--reference", str(reference),
            ]), contextlib.redirect_stdout(stdout):
                self.assertEqual(validate(), 0)
            results = json.loads(stdout.getvalue())
            self.assertEqual(results["summary"]["width_m"]["matched_count"], 2)
            self.assertEqual(results["summary"]["width_m"]["mae"], 0)
            self.assertEqual(results["summary"]["grade_pct"]["matched_count"], 1)
            self.assertEqual(results["summary"]["grade_pct"]["mae"], 0)
            self.assertEqual(results["stations"][1]["grade_pct"]["status"], "interval_mismatch")
            self.assertEqual(results["stations"][2]["width_m"]["status"], "unmeasured")

            with rasterio.open(dem, "r+") as dst:
                elevations = dst.read(1)
                elevations[:10, :] = 0
                elevations[5, 10] = np.nan
                elevations[5, 25] = np.nan
                dst.write(elevations, 1)
            with patch("sys.argv", measurement_args):
                measure()
            screening = json.loads(report.read_text())
            coverage = screening["measurement_coverage"]
            self.assertEqual(coverage["width"]["unmeasured_stations_m"], [10])
            self.assertEqual(coverage["grade"]["unmeasured_end_stations_m"], [10, 20, 30])
            grade_checks = [
                (row["station_m"], row["measured_value"]) for row in screening["results"]
                if row["violation_type"] == "gradient"
            ]
            self.assertEqual(grade_checks, [(40, 0)])
