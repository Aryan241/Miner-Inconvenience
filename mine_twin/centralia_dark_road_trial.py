"""Test dark-road adaptation on the Centralia gap identified in the route review."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from rasterio.vrt import WarpedVRT
from shapely.geometry import LineString, Polygon
from shapely.ops import linemerge, unary_union
import networkx as nx
import torch
from scipy.special import expit
from scipy.ndimage import binary_closing, binary_propagation, distance_transform_edt, gaussian_filter
from skimage.morphology import disk, skeletonize

from mine_twin import centralia_south_validation as south
from mine_twin import centralia_transfer_trial as curve
from mine_twin.centralia_unet_trial import fit
from mine_twin.candidate_connections import propose_connections
from mine_twin.pipeline_phase2 import extract_candidate_centerlines, skeleton_to_graph
from mine_twin.unet_roads import load_model, predict_shifted_logits, predict_tiled_logits


def main(retrain=False, smoothing=False, tile_shift=False):
    torch.manual_seed(17)
    torch.set_num_threads(4)
    output = Path("output/centralia")
    with (rasterio.open("data/centralia/combined_dem.tif") as dem,
          rasterio.open("data/centralia/photo.tif") as photo,
          WarpedVRT(photo, crs=dem.crs, transform=dem.transform,
                    width=dem.width, height=dem.height,
                    resampling=rasterio.enums.Resampling.bilinear) as aligned):
        rgb = aligned.read([1, 2, 3]).transpose(1, 2, 0)
        grid = dem.transform
        valid = dem.read_masks(1) > 0
        references = {}
        for name, labels, window, ratio, review in (
            ("southern", south, Window(0, 8650, 1800, 1350), 2.5, (50, 535)),
            ("curved", curve, Window(4400, 2300, 3400, 3300), 5, (25, 580)),
        ):
            photo_grid = photo.window_transform(window)
            y = np.linspace(*review, 500)
            x = (np.interp(y, labels.ROWS, labels.LEFT)
                 + np.interp(y, labels.ROWS, labels.RIGHT)) / 2
            references[name] = LineString([photo_grid * (px * ratio, py * ratio)
                                            for px, py in zip(x, y)])

    # Map coordinates digitized on the 760-pixel review image.
    scale = rgb.shape[1] / 760
    train_x = np.array([0, 15, 30, 45, 60, 75, 90])
    train_y = [339, 328, 320, 317, 315, 315, 315]
    region = rgb[round(250*scale):round(381*scale), :round(90*scale)]
    rows, cols = np.indices(region.shape[:2])
    mask = np.abs(rows / scale + 250 - np.interp(cols / scale, train_x, train_y)) <= 5
    photo_sample = np.asarray(Image.fromarray(region).resize((224, 224)))
    mask_sample = np.asarray(Image.fromarray(mask).resize((224, 224), Image.Resampling.NEAREST))

    # The holdout begins 40 preview pixels east of the training area.
    gap = [(130, 325), (150, 328), (175, 331), (205, 333), (230, 334), (255, 331)]
    branch = Polygon([(245, 240), (325, 240), (325, 316), (245, 316)])
    reference = LineString([grid * (x*scale, y*scale) for x, y in gap])
    branch_area = Polygon([grid * (x*scale, y*scale) for x, y in branch.exterior.coords])
    initial = output / "site-calibrated/centralia_unet.pth"
    baseline = load_model(initial).eval()
    checkpoint = output / "dark_road_adapted.pth"
    if retrain:
        adapted = load_model(initial)
        fit(adapted, external=((0, photo_sample, mask_sample),))
        torch.save(adapted.state_dict(), checkpoint)
    adapted = load_model(checkpoint).eval()
    original_score = expit(predict_tiled_logits(baseline, rgb))
    adapted_score = expit(predict_tiled_logits(adapted, rgb))
    original_mask, adapted_mask = original_score >= .5, adapted_score >= .5
    variants = {
        "Baseline": original_mask,
        "Adapted": adapted_mask,
        "Either model": original_mask | adapted_mask,
        "Mean score": (original_score + adapted_score) >= 1,
    }
    # Grow from confident road pixels into adjacent weaker predictions.
    # Close local holes before skeletonizing, using a radius of about 2 m.
    mean_score = (original_score + adapted_score) / 2
    supported = binary_propagation((mean_score >= .65) & valid,
                                   mask=(mean_score >= .30) & valid)
    radius = round(2 / abs(grid.a))
    variants["Connected weak pixels"] = supported
    variants["Closed local gaps"] = (binary_closing(supported, structure=disk(radius),
                                                   border_value=0) | supported)
    comparisons = []
    records = []
    route_sets = {name: list(extract_candidate_centerlines(mask & valid, grid))
                  for name, mask in variants.items()}
    route_sets["Both route sets"] = route_sets["Baseline"] + route_sets["Mean score"]
    if tile_shift:
        shifted = (expit(predict_shifted_logits(baseline, rgb, 96))
                   + expit(predict_shifted_logits(adapted, rgb, 96))) / 2
        route_sets = {"Original tiles": route_sets["Mean score"]}
        for name, score in (("Shifted tiles", shifted),
                            ("Average of tile grids", (mean_score + shifted) / 2)):
            mask = (score >= .5) & valid
            route_sets[name] = list(extract_candidate_centerlines(mask, grid))
    elif smoothing:
        coverage = valid.astype(np.float32)
        route_sets = {"Baseline": route_sets["Baseline"], "Mean score": route_sets["Mean score"]}
        for sigma_m in (1, 2, 3, 4):
            sigma_px = (sigma_m / abs(grid.e), sigma_m / abs(grid.a))
            weights = gaussian_filter(coverage, sigma_px)
            blurred = gaussian_filter(mean_score * coverage, sigma_px)
            mask = (blurred >= .5 * weights) & valid
            route_sets[f"Smoothed scores ({sigma_m} m)"] = list(extract_candidate_centerlines(mask, grid))
        route_sets["Mean + 4 m routes"] = (route_sets["Mean score"]
                                           + route_sets["Smoothed scores (4 m)"])
        original = route_sets["Mean + 4 m routes"]
        connections = list(propose_connections(original, np.where(valid, mean_score, np.nan), grid))
        print(f"Proposed {len(connections)} connections totalling {sum(line.length for line in connections):.1f} m")
        route_sets["With candidate connections"] = original + connections
    else:
        mean_mask = variants["Mean score"] & valid
        clearance = distance_transform_edt(np.pad(mean_mask, 1),
                                          sampling=(abs(grid.e), abs(grid.a)))[1:-1, 1:-1]
        for minimum_clearance in (0, 1, 2):
            graph = skeleton_to_graph(skeletonize(clearance > minimum_clearance))
            if minimum_clearance:
                graph.remove_nodes_from([node for group in nx.connected_components(graph)
                                         if len(group) < 25 for node in group])
            segments = [
                LineString([grid * (col + .5, row + .5) for row, col in (first, second)])
                for first, second in graph.edges
            ]
            network = linemerge(segments)
            label = f"Network with {minimum_clearance} m clearance"
            route_sets[label] = list(getattr(network, "geoms", [network])) if segments else []
    if smoothing:
        # Trace additional long branches from the skeleton after removing
        # pixels near the principal paths already presented for review.
        original = route_sets["Mean + 4 m routes"]
        covered = rasterize(
            [(line.buffer(2), 1) for line in original], out_shape=valid.shape,
            transform=grid, dtype="uint8",
        ).astype(bool)
        skeleton = skeletonize(variants["Mean score"] & valid)
        residual = skeleton & ~covered
        for minimum in (12, 20, 30):
            extra = list(extract_candidate_centerlines(residual, grid, minimum))
            print(f"Residual branches at {minimum} m: {len(extra)}")
            route_sets[f"Residual branches ({minimum} m)"] = original + extra
            if minimum == 12:
                strong = []
                for line in extra:
                    points = [line.interpolate(distance).coords[0]
                              for distance in np.linspace(0, line.length, int(line.length) + 1)]
                    cols, rows = np.floor([(~grid) * point for point in points]).astype(int).T
                    if (np.median(mean_score[rows, cols]) >= .85
                            and LineString([points[0], points[-1]]).length >= .85 * line.length):
                        strong.append(line)
                route_sets["Strong direct residual branches"] = original + strong

    sheet = Image.new("RGB", (750, 242 * len(route_sets)), "white")
    for index, (name, routes) in enumerate(route_sets.items()):
        network = unary_union(routes)
        def reached_length(trace):
            # Distant branches cannot contribute to a 5 m match.
            neighborhood = trace.envelope.buffer(6)
            local = network.intersection(neighborhood)
            return trace.intersection(local.buffer(5)).length

        reached = reached_length(reference)
        print(name, reference.length, reached, branch_area.intersection(network).length)
        for label, trace in references.items():
            comparisons.append([name, label, trace.length, reached_length(trace),
                                network.length])
        records.append([name, reference.length, reached, branch_area.intersection(network).length])
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        for route in routes:
            draw.line([(~grid)*point for point in route.coords], fill="cyan", width=2)
        draw.line([(x*scale, y*scale) for x, y in gap], fill="yellow", width=2)
        crop = image.crop(tuple(round(v*scale) for v in (110, 240, 330, 365))).resize((750, 220))
        sheet.paste(crop, (0, 22+index*242))
        ImageDraw.Draw(sheet).text((5, 4+index*242), f"{name} | Cyan: candidate lines | Yellow: held-out gap", fill="black")
    suffix = "_tile_shift" if tile_shift else "_smoothing" if smoothing else ""
    sheet.save(output / f"dark_road_trial{suffix}.png")
    with (output / f"dark_road_trial{suffix}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "reference_gap_m", "within_5m_m", "off_road_review_area_line_m"])
        writer.writerows(records)
    with (output / f"dark_road_full_scene{suffix}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "corridor", "reference_m", "within_5m_m",
                         "total_candidate_m"])
        writer.writerows(comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoothing", action="store_true")
    mode.add_argument("--tile-shift", action="store_true")
    args = parser.parse_args()
    main(args.retrain, args.smoothing, args.tile_shift)
