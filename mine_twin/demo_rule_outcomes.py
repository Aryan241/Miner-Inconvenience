"""Exercise Phase 2 pass, flag and indeterminate outcomes on a synthetic road."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from mine_twin.mine_demo import build_demo
from mine_twin.provenance import write_sidecar


def run():
    output = {"source": "synthetic_software_verification", "outcomes": {}}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        build_demo(root)
        dem = root / "later.tif"
        write_sidecar(dem, scale_source="known_baseline", note="Synthetic grid with known dimensions")
        config_path = root / "test_rules.yaml"
        config = yaml.safe_load((root / "example_rules.yaml").read_text())
        config["provenance"]["fleet_dimensions"] = "confirmed"
        config["rule_review"] = {
            "applicable_source": "Synthetic software test thresholds",
            "reviewed_by": "Test fixture",
            "reviewed_on": "Synthetic example",
        }
        config["dgms_rules"]["haul_road"].update(formula="one_way", source="Test width threshold")
        config["dgms_rules"]["gradient"]["source"] = "Test grade threshold"
        result_path = root / "screening.json"
        for expected, vehicle_width, max_grade in (("COMPLIANT", 0.5, 0.06),
                                                    ("FLAGGED", 2.0, 0.04),
                                                    ("INDETERMINATE", 2.0, 0.04)):
            config["dgms_rules"]["haul_road"]["largest_vehicle_width_m"] = vehicle_width
            config["dgms_rules"]["gradient"]["max_general"] = max_grade
            if expected == "INDETERMINATE":
                config.pop("rule_review")
            config_path.write_text(yaml.safe_dump(config))
            subprocess.run([
                sys.executable, "-m", "mine_twin.pipeline_phase2",
                "--dem", str(dem), "--road_mask_in", str(root / "road_mask.tif"),
                "--road_centerline", str(root / "road_alignment.geojson"),
                "--config", str(config_path), "--output", str(result_path),
                "--road_mask_out", str(root / "checked_mask.tif"),
                "--centerline_out", str(root / "checked_alignment.json"),
            ], check=True, stdout=subprocess.DEVNULL)
            report = json.loads(result_path.read_text())
            records = [row for row in report["results"]
                       if row["violation_type"] in {"haul_road_width", "gradient"}]
            types = {kind: [row for row in records if row["violation_type"] == kind]
                     for kind in ("haul_road_width", "gradient")}
            if tuple(map(len, types.values())) != (5, 4) or any(row["status"] != expected for row in records):
                raise RuntimeError(f"Expected five width and four grade records marked {expected}")
            output["outcomes"][expected] = {
                "rule_config_sha256": report["rule_configuration"]["sha256"],
                "rule_review": report["rule_configuration"]["review"],
                "width": types["haul_road_width"],
                "grade": types["gradient"],
            }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON file for the verification results")
    args = parser.parse_args()
    results = run()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
