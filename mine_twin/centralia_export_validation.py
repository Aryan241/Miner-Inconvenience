"""Validate the Phase 2 GIS export against the Centralia photo traces."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
from rasterio.windows import Window
from shapely.geometry import GeometryCollection, LineString, Point, Polygon, mapping, shape
from shapely.ops import unary_union

from mine_twin import centralia_south_validation as south
from mine_twin import centralia_transfer_trial as curve


def review_order(lines, proximity_m):
    """Prioritize candidates that show the most route outside previously seen areas."""
    remaining = list(range(len(lines)))
    visited = GeometryCollection()
    order = []
    while remaining:
        next_route = max(remaining, key=lambda index: lines[index].difference(visited).length)
        remaining.remove(next_route)
        order.append(next_route)
        visited = visited.union(lines[next_route].buffer(proximity_m))
    return order


def main(score_agreement=False):
    output = Path("output/centralia")
    with (rasterio.open("data/centralia/photo.tif") as photo,
          rasterio.open("data/centralia/combined_dem.tif") as dem):
        references = {}
        for name, trace, window, ratio, interval in (
            ("Southern", south, Window(0, 8650, 1800, 1350), 2.5, (50, 535)),
            ("Curved", curve, Window(4400, 2300, 3400, 3300), 5, (25, 580)),
        ):
            transform = photo.window_transform(window)
            rows = np.linspace(*interval, 500)
            columns = (np.interp(rows, trace.ROWS, trace.LEFT)
                       + np.interp(rows, trace.ROWS, trace.RIGHT)) / 2
            references[name] = LineString([transform * (x * ratio, y * ratio)
                                           for x, y in zip(columns, rows)])
        scale = dem.width / 760
        references["Dark stretch"] = LineString([
            dem.transform * (x * scale, y * scale)
            for x, y in [(130, 325), (150, 328), (175, 331), (205, 333), (230, 334), (255, 331)]
        ])
        false_turn = Polygon([dem.transform * (x * scale, y * scale)
                              for x, y in [(245, 240), (325, 240), (325, 316), (245, 316)]])
        with WarpedVRT(photo, crs=dem.crs, transform=dem.transform, width=dem.width,
                       height=dem.height, resampling=Resampling.bilinear) as aligned:
            rgb = aligned.read([1, 2, 3]).transpose(1, 2, 0)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        pixel = ~dem.transform

        original_name = "refined_candidates.geojson"
        compact_name = "refined_candidates_compact.geojson"

        compact_bytes = (output / compact_name).read_bytes()
        compact = json.loads(compact_bytes)["features"]
        ranked = sorted(compact, key=lambda feature: feature["properties"]["length_rank"])
        lines = [shape(transform_geom("EPSG:4326", dem.crs, feature["geometry"]))
                 for feature in ranked]
        # Use the benchmark's proximity distance so a repeated view contributes
        # less to the review order. The reference traces do not affect the order.
        priority = review_order(lines, proximity_m=5)
        if score_agreement:
            import torch
            from mine_twin.image_roads import predict_survey_crop

            torch.set_num_threads(4)
            scores = [
                predict_survey_crop(output / checkpoint, photo.name, dem, road_score=True)
                for checkpoint in ("site-calibrated/centralia_unet.pth", "dark_road_adapted.pth")
            ]
            agreement = []
            for line in lines:
                positions = [pixel * line.interpolate(distance).coords[0]
                             for distance in np.linspace(0, line.length, max(2, int(line.length)))]
                cols, rows = np.floor(positions).astype(int).T
                support = (scores[0][rows, cols] >= .5) & (scores[1][rows, cols] >= .5)
                agreement.append(float(support.mean()))
            order = sorted(range(len(lines)), key=agreement.__getitem__, reverse=True)
            with (output / "compact_agreement_priority.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["rank", "length_rank", "fraction_supported_by_both",
                                 "corridor", "cumulative_reference_covered_pct"])
                for rank in (2, 3, 5, 10, len(lines)):
                    network = unary_union([lines[i] for i in order[:rank]])
                    for name, reference in references.items():
                        local = network.intersection(reference.envelope.buffer(6))
                        matched = reference.intersection(local.buffer(5)).length
                        writer.writerow([rank, ranked[order[rank-1]]["properties"]["length_rank"],
                                         round(agreement[order[rank-1]], 3), name,
                                         round(matched / reference.length * 100, 2)])

        image.save(output / "review_aerial.png")
        review_data = {
            "layerId": hashlib.sha256(compact_bytes).hexdigest(),
            "width": dem.width,
            "height": dem.height,
            "reviewOrder": [ranked[index]["properties"]["length_rank"] for index in priority],
            "routes": [
                {"rank": feature["properties"]["length_rank"],
                 "length": feature["properties"]["length_m"],
                 "points": [[round(x, 2), round(y, 2)]
                            for x, y in (pixel * point for point in line.coords)]}
                for feature, line in zip(ranked, lines, strict=True)
            ],
        }
        (output / "review_routes.js").write_text(
            "window.centraliaReview = " + json.dumps(review_data, allow_nan=False) + ";\n",
            encoding="utf-8",
        )

        with (output / "compact_review_priority.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["candidates_reviewed", "corridor", "reference_covered_pct",
                             "candidate_length_m"])
            for count in (2, 3, 5, 10, len(lines)):
                network = unary_union(lines[:count])
                for name, reference in references.items():
                    local = network.intersection(reference.envelope.buffer(6))
                    matched = reference.intersection(local.buffer(5)).length
                    writer.writerow([count, name, round(matched / reference.length * 100, 2),
                                     round(sum(line.length for line in lines[:count]), 2)])

        with (output / "review_order_comparison.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["order", "candidates_reviewed", "route_ranks", "corridor",
                             "reference_covered_pct"])
            for label, indices in (("length", list(range(len(lines)))), ("new_ground", priority)):
                for count in (2, 3, 5, 10, len(lines)):
                    selected = indices[:count]
                    network = unary_union([lines[index] for index in selected])
                    ranks = " ".join(str(ranked[index]["properties"]["length_rank"])
                                     for index in selected)
                    for name, reference in references.items():
                        local = network.intersection(reference.envelope.buffer(6))
                        matched = reference.intersection(local.buffer(5)).length
                        writer.writerow([label, count, ranks, name,
                                         round(matched / reference.length * 100, 2)])

        candidates = unary_union(lines)
        gap_features = []
        for name, reference in references.items():
            local = candidates.intersection(reference.envelope.buffer(6))
            missing = reference.difference(local.buffer(5))
            for gap in getattr(missing, "geoms", (missing,)):
                if gap.is_empty or gap.length == 0:
                    continue
                start, end = sorted(reference.project(Point(point))
                                    for point in (gap.coords[0], gap.coords[-1]))
                gap_features.append({
                    "type": "Feature",
                    "geometry": transform_geom(dem.crs, "EPSG:4326", mapping(gap)),
                    "properties": {"reference": name, "start_m": round(start, 2),
                                   "end_m": round(end, 2), "length_m": round(gap.length, 2)},
                })
        gap_features.sort(key=lambda feature: feature["properties"]["length_m"], reverse=True)
        (output / "reference_gaps.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": gap_features}, indent=2,
                       allow_nan=False) + "\n", encoding="utf-8"
        )

        with (output / "phase2_route_export_validation.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["export", "corridor", "reference_m", "within_5m_m", "coverage_pct",
                             "false_turn_area_line_m", "exported_lines"])
            exports = ["combined_phase2_candidates.geojson", original_name, compact_name]
            contrast_name = "full_scene_contrast_candidates.geojson"
            if (output / contrast_name).is_file():
                exports.append(contrast_name)
            for name in exports:
                features = json.loads((output / name).read_text())["features"]
                network = unary_union([shape(transform_geom("EPSG:4326", dem.crs, f["geometry"]))
                                       for f in features])
                if name == "refined_candidates.geojson":
                    for feature in features:
                        line = shape(transform_geom("EPSG:4326", dem.crs, feature["geometry"]))
                        color = "#43dcfa" if feature["properties"]["method"] == "mean_score" else "#67e88d"
                        draw.line([pixel * point for point in line.coords], fill=color, width=3)
                    for reference in references.values():
                        for distance in np.arange(0, reference.length, 9):
                            first = reference.interpolate(distance)
                            last = reference.interpolate(min(distance + 5, reference.length))
                            draw.line([pixel * first.coords[0], pixel * last.coords[0]],
                                      fill="#ffd646", width=3)
                    image.save(output / "refined_phase2_overlay.png")
                branch_length = network.intersection(false_turn).length
                for label, reference in references.items():
                    local = network.intersection(reference.envelope.buffer(6))
                    reached = reference.intersection(local.buffer(5)).length
                    writer.writerow([name, label, round(reference.length, 2), round(reached, 2),
                                     round(100 * reached / reference.length, 2),
                                     round(branch_length, 2), len(features)])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-agreement", action="store_true")
    main(parser.parse_args().score_agreement)
