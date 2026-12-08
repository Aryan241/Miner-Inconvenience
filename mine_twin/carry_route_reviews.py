"""Carry photo-review decisions forward to an append-only candidate export."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


FIELDS = ("layer_id", "length_rank", "length_m", "photo_review")
DECISIONS = {"unreviewed", "visible_road", "needs_correction", "unclear"}


def read_layer(path):
    content = path.read_bytes()
    layer = json.loads(content)
    if layer.get("type") != "FeatureCollection":
        raise ValueError("Expected a candidate GeoJSON FeatureCollection")
    return sha256(content).hexdigest(), layer["features"]


def carry(original, expanded, decisions, output):
    original_id, original_features = read_layer(original)
    expanded_id, expanded_features = read_layer(expanded)
    if expanded_features[:len(original_features)] != original_features:
        raise ValueError("The new layer must preserve every original candidate in order")

    original_routes = {
        str(feature["properties"]["length_rank"]): float(feature["properties"]["length_m"])
        for feature in original_features
    }
    ranks = [str(feature["properties"]["length_rank"]) for feature in expanded_features]
    if len(set(ranks)) != len(ranks):
        raise ValueError("Candidate IDs must be unique")
    with decisions.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Expected a photo-review decisions CSV")
        saved = {}
        for row in reader:
            rank = row["length_rank"]
            if (row["layer_id"] != original_id or rank not in original_routes or rank in saved
                    or row["photo_review"] not in DECISIONS
                    or float(row["length_m"]) != original_routes[rank]):
                raise ValueError("Decisions do not match the original candidate layer")
            saved[rank] = row["photo_review"]
    if saved.keys() != original_routes.keys():
        raise ValueError("The original decisions CSV must list every original candidate")

    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for feature, rank in zip(expanded_features, ranks, strict=True):
            length = feature["properties"]["length_m"]
            # Match the browser's string representation for whole-number lengths.
            writer.writerow([expanded_id, rank, f"{length:.15g}", saved.get(rank, "unreviewed")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("expanded", type=Path)
    parser.add_argument("decisions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        carry(args.original, args.expanded, args.decisions, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
