"""Compare one route's measurements with independent survey cross-sections."""

import argparse
import csv
import json
import math


def number(value):
    if value is None or value == "":
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Measurements and stations must be finite.")
    return result


def indexed(rows):
    result = {}
    for row in rows:
        station = number(row["station_m"])
        if station is None or station < 0 or station in result:
            raise ValueError("Each station must be nonnegative and unique.")
        result[station] = row
    return result


def compare_road(report, reference_rows):
    sections = indexed(report["cross_sections"])
    reference = indexed(reference_rows)
    results = []
    for station, row in sorted(reference.items()):
        section = sections.get(station, {})
        result = {"station_m": station}
        for metric, truth, estimate in (
            ("width_m", number(row["width_m"]), number(section.get("width_m"))),
            ("grade_pct", number(row["grade_pct"]),
             None if section.get("gradient") is None else 100 * number(section["gradient"])),
        ):
            if truth is None:
                continue
            if truth < 0:
                raise ValueError("Reference width and grade magnitude must be nonnegative.")
            status = "matched"
            if estimate is None:
                status = "unmeasured"
            elif metric == "grade_pct":
                start = number(row["grade_start_m"])
                measured_start = number(section.get("grade_start_m"))
                if measured_start is None:
                    status = "interval_unverified"
                elif start is None or not math.isclose(start, measured_start, rel_tol=0, abs_tol=1e-8):
                    status = "interval_mismatch"
            result[metric] = {
                "status": status,
                "reference": truth,
                "estimate": estimate,
                "error": estimate - truth if status == "matched" else None,
            }
        results.append(result)

    summary = {}
    for metric in ("width_m", "grade_pct"):
        values = [row[metric] for row in results if metric in row]
        errors = [value["error"] for value in values if value["error"] is not None]
        summary[metric] = {
            "error_unit": "m" if metric == "width_m" else "percentage points",
            "reference_count": len(values),
            "matched_count": len(errors),
            "mae": sum(map(abs, errors)) / len(errors) if errors else None,
            "bias": sum(errors) / len(errors) if errors else None,
        }
    return {"summary": summary, "stations": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, help="Phase 2 JSON for one surveyed route")
    parser.add_argument("--reference", required=True,
                        help="CSV with station_m,width_m,grade_start_m,grade_pct")
    args = parser.parse_args()
    try:
        with open(args.report, encoding="utf-8") as file:
            report = json.load(file)
        with open(args.reference, newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not {"station_m", "width_m", "grade_start_m", "grade_pct"} <= set(reader.fieldnames or []):
                raise ValueError("Reference CSV requires station_m,width_m,grade_start_m,grade_pct.")
            result = compare_road(report, reader)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Road validation failed: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if any(m["matched_count"] for m in result["summary"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
