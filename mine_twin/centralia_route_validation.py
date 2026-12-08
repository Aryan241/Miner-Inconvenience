"""Compare fully automatic centreline coverage on two Centralia corridors."""
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry import LineString, Polygon, box, mapping
from shapely.ops import unary_union
import torch
from scipy.ndimage import distance_transform_edt

from mine_twin import centralia_south_validation as south
from mine_twin import centralia_transfer_trial as curve
from mine_twin.image_roads import predict_survey_crop
from mine_twin.pipeline_phase2 import extract_candidate_centerlines, extract_centerline


def main():
    torch.set_num_threads(4)
    root = Path("output/centralia")
    checkpoints = {
        "centralia": root / "site-calibrated/centralia_unet.pth",
        "mixed": root / "site-calibrated/cross-site-unet/centralia_unet.pth",
    }
    with (rasterio.open("data/centralia/photo.tif") as photo,
          (root / "route_validation.csv").open("w", newline="") as stream):
        writer = csv.writer(stream)
        writer.writerow(["corridor", "checkpoint", "reviewed_prediction_m", "on_road_m",
                         "reference_route_m", "reference_within_5m_of_prediction_m"])
        for name, labels, window, preview_width, limits in (
            ("south", south, Window(0, 8650, 1800, 1350), 720, (50, 535)),
            ("curved", curve, Window(4400, 2300, 3400, 3300), 680, (25, 580)),
        ):
            grid = photo.window_transform(window)
            pixels_per_preview = window.width / preview_width

            def world(points):
                return [grid * (x * pixels_per_preview, y * pixels_per_preview)
                        for x, y in points]

            left = list(zip(labels.LEFT, labels.ROWS))
            right = list(zip(labels.RIGHT, labels.ROWS))
            lower_left, upper_right = world([(0, limits[1]), (preview_width, limits[0])])
            area = box(*lower_left, *upper_right)
            road = Polygon(world(left + right[::-1])).intersection(area)
            reference = LineString(world(zip((np.asarray(labels.LEFT) + labels.RIGHT)/2,
                                             labels.ROWS))).intersection(area)
            dem_name = "south_dem" if name == "south" else "curved_dem"
            with rasterio.open(f"data/centralia/{dem_name}.tif") as dem:
                valid = dem.read_masks(1) > 0
                scores = {name: predict_survey_crop(weights, photo.name, dem, road_score=True)
                          for name, weights in checkpoints.items()}
                first, second = scores.values()
                scores["mean"] = (first + second) / 2
                scores["either"] = np.maximum(first, second)
                scores["both"] = np.minimum(first, second)
                masks = {model: (probability >= .5) & valid
                         for model, probability in scores.items()}
                pixel_size = (abs(dem.transform.e), abs(dem.transform.a))
                for model in checkpoints:
                    distance = distance_transform_edt(np.pad(masks[model], 1), sampling=pixel_size)
                    masks[f"{model}_clearance_1.5m"] = distance[1:-1, 1:-1] > 1.5
                routes = list(extract_candidate_centerlines(masks["centralia"], dem.transform))
                features = [{"type": "Feature", "geometry": mapping(line),
                             "properties": {"length_m": round(line.length, 1), "status": "candidate"}}
                            for line in routes]
                (root / f"{name}_candidate_routes.geojson").write_text(json.dumps({
                    "type": "FeatureCollection",
                    "crs": {"type": "name", "properties": {"name": str(dem.crs)}},
                    "features": features,
                }, indent=2) + "\n")
                reviewed_network = unary_union(routes).intersection(area)
                writer.writerow([name, "centralia_all_components_25m", reviewed_network.length,
                                 reviewed_network.intersection(road).length, reference.length,
                                 reference.intersection(reviewed_network.buffer(5)).length])
                for model, mask in masks.items():
                    line = extract_centerline(mask, dem.transform)
                    if line is None:
                        writer.writerow([name, model, 0, 0, reference.length, 0])
                        continue
                    reviewed = line.intersection(area)
                    writer.writerow([name, model, reviewed.length,
                                     reviewed.intersection(road).length, reference.length,
                                     reference.intersection(reviewed.buffer(5)).length])


if __name__ == "__main__":
    main()
