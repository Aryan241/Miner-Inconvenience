import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from mine_twin.mine_demo import build_demo, package_demo, replay_water_levels


class MineDemoTest(unittest.TestCase):
    def test_archive_uses_only_synthetic_rule_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = build_demo(root / "demo")
            archive_path = root / "demo.zip"
            package_demo(report_path.parent, archive_path)
            fixture = (Path(__file__).resolve().parents[1] / "config" / "demo_rules.yaml").read_bytes()
            with ZipFile(archive_path) as archive:
                self.assertEqual(archive.read("example_rules.yaml"), fixture)
                self.assertNotIn("config.yaml", archive.namelist())
                report = json.loads(archive.read("demo_report.json"))
                self.assertEqual(report["road_assessment"]["config_sha256"],
                                 hashlib.sha256(fixture).hexdigest())

    def test_supplied_water_log_replays_at_arrival_and_expires(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "water.csv"
            log.write_text("observed_min,received_min,water_level_m\n2,3,1.7\n19,20,0.6\n")
            report = json.loads(build_demo(root, water_log=log).read_text())
            sump = report["sump"]
            self.assertIn("Supplied log", sump["source_label"])
            self.assertEqual([row["water_level_m"] for row in sump["observations"]],
                             [None, 1.7, None, 0.6, None])
            self.assertAlmostEqual(sump["observations"][2]["elapsed_min"], 7 + 1 / 60)

    def test_invalid_log_is_rejected_before_generating_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "water.csv"
            log.write_text("observed_min,received_min,water_level_m\n5,3,1.7\n")
            with self.assertRaisesRegex(ValueError, "line 2"):
                build_demo(root / "out", water_log=log)
            self.assertFalse((root / "out").exists())

    def test_replay_expires_after_cutoff_and_ignores_duplicate(self):
        readings = [
            {"observed_min": 2, "received_min": 3, "water_level_m": 1.7},
            {"observed_min": 2, "received_min": 4, "water_level_m": 1.7},
        ]
        states = list(replay_water_levels(readings, [0, 3, 7, 8], 5))
        self.assertEqual([s["water_level_m"] for s in states], [None, 1.7, 1.7, None])
        self.assertEqual([s["ignored_readings"] for s in states], [0, 0, 1, 1])

    def test_synthetic_surveys_to_report(self):
        with tempfile.TemporaryDirectory() as directory:
            report_path = build_demo(Path(directory))
            report = json.loads(report_path.read_text())
            self.assertEqual(report["source"], "synthetic")
            cells = [value for row in report["plan"]["cells"] for value in row]
            self.assertEqual([cells.count(value) for value in range(1, 5)], [246, 25, 6, 6])
            self.assertEqual(report["plan"]["stations"][1], [10.5, 5])
            example = report["road_assessment"]["example"]
            self.assertEqual(example["measured_value"], 6)
            self.assertEqual(example["status"], "INDETERMINATE")
            self.assertIn("site_rule_applicability_unverified", example["blocked_by"])
            sections = report["road_sections"]
            self.assertEqual([row["width_m"] for row in sections], [6.0] * 5)
            self.assertEqual([row["station_m"] for row in sections], [0, 10, 20, 30, 40])
            self.assertEqual([row["gradient"] for row in sections], [None, .05, .05, .05, .05])
            change = report["volumetric_change"]
            self.assertEqual(change["cut_volume_m3"], 6)
            self.assertEqual(change["fill_volume_m3"], 12)
            self.assertEqual(change["stable_ground"]["valid_cells"], 20)
            self.assertEqual(change["stable_ground"]["rmse_m"], 0)
            self.assertEqual(change["net_volume_m3"], 6)
            self.assertEqual(change["change_map"], "later_change_map.tif")
            self.assertTrue((report_path.parent / change["change_map"]).is_file())
            self.assertTrue((report_path.parent / change["stable_ground"]["mask"]).is_file())
            sump = report["sump"]
            self.assertEqual(sump["terrain_depression_volume_m3"], 50)
            self.assertEqual(
                [row["water_level_m"] for row in sump["observations"]],
                [0.4, 1.0, 1.7, 1.7, None],
            )
            html = report_path.with_suffix(".html").read_text(encoding="utf-8")
            late, stale = sump["observations"][-2:]
            self.assertEqual((late["elapsed_min"], late["last_observed_min"],
                              late["ignored_readings"]), (12, 10, 1))
            self.assertEqual(stale["last_observed_min"], 10)
            self.assertIn("Synthetic mine demonstration", html)
            self.assertIn("Example inspection threshold reached", html)
