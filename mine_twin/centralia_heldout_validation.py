"""Score the exported Centralia candidates in a separately photo-traced area."""

import json
from pathlib import Path

from PIL import Image, ImageDraw
import rasterio
from rasterio.warp import transform_geom
from shapely.geometry import LineString, box, mapping, shape

from mine_twin.validate_road_candidates import validate

# Digitized from the aerial image at 760 pixels wide, before inspecting
# detections. The box contains one visible road and surrounding terrain.
REVIEW_BOX = (270, 385, 465, 505)
ROAD = [(268, 467), (290, 457), (310, 450), (330, 445), (350, 441),
        (370, 437), (390, 432), (410, 426), (430, 421), (450, 417), (467, 417)]


def main():
    root = Path("output/centralia")
    with rasterio.open("data/centralia/combined_dem.tif") as dem:
        crs = dem.crs
        scale = dem.width / 760
        grid = dem.transform
    bounds = box(*REVIEW_BOX)
    trace = LineString(ROAD)

    def to_world(point):
        x, y = point
        return grid * (x * scale, y * scale)

    def as_collection(geometry):
        return {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {}, "geometry":
             transform_geom(crs, "EPSG:4326", mapping(geometry))}
        ]}

    west, north, east, south = REVIEW_BOX
    reviewed = box(*to_world((west, north)), *to_world((east, south)))
    # Conservative envelopes of the full source crops used for Centralia training.
    calibration_corridor = box(512220.7, 5178750.9, 512500.7, 5178880.9)
    dark_calibration = box(*to_world((0, 250)), *to_world((90, 381)))
    if reviewed.intersects(calibration_corridor) or reviewed.intersects(dark_calibration):
        raise ValueError("The evaluation area overlaps a model training crop")
    area = as_collection(reviewed)
    reference_line = LineString([to_world(point) for point in ROAD])
    reference = as_collection(reference_line)
    local_reference = reference_line.intersection(reviewed)
    output = {}
    sensitivity = {}
    refined_review_pieces = []
    with Image.open(root / "review_aerial.png") as aerial:
        image = aerial.resize((760, round(aerial.height / scale))).crop(REVIEW_BOX)
    figure = Image.new("RGB", (2 * image.width * 2, image.height * 2 + 24), "white")

    for column, filename in enumerate(("combined_phase2_candidates.geojson",
                                       "refined_candidates_compact.geojson")):
        candidates = json.loads((root / filename).read_text())
        output[filename] = validate(candidates, reference, area, crs, 5)
        sensitivity[filename] = [
            validate(candidates, reference, area, crs, tolerance)
            for tolerance in (1, 2, 3, 4)
        ]
        panel = image.resize((image.width * 2, image.height * 2))
        draw = ImageDraw.Draw(panel)
        fragments = []

        def display(points):
            return [((x - west) * 2, (y - north) * 2) for x, y in points]

        for feature in candidates["features"]:
            projected = shape(transform_geom("EPSG:4326", crs, feature["geometry"]))
            local = projected.intersection(reviewed)
            for piece in getattr(local, "geoms", (local,)):
                if piece.geom_type == "LineString" and piece.length:
                    reached = local_reference.intersection(piece.buffer(5)).length
                    fragments.append({
                        "route_id": feature["properties"]["length_rank"],
                        "continuous_length_m": round(piece.length, 2),
                        "reference_covered_m_at_5m": round(reached, 2),
                    })
                    if column == 1:
                        refined_review_pieces.append({
                            "type": "Feature",
                            "properties": {
                                "source_route_id": feature["properties"]["length_rank"],
                                "status": "candidate_for_review",
                            },
                            "geometry": transform_geom(crs, "EPSG:4326", mapping(piece)),
                        })
            pixels = LineString([(x / scale, y / scale) for x, y in
                                 ((~grid) * point for point in projected.coords)])
            clipped = pixels.intersection(bounds)
            for line in getattr(clipped, "geoms", (clipped,)):
                if line.geom_type == "LineString" and not line.is_empty:
                    draw.line(display(line.coords), fill="#53e6ff", width=3)
        for start in range(0, int(trace.length), 9):
            draw.line(display([trace.interpolate(start).coords[0],
                               trace.interpolate(start + 4).coords[0]]),
                      fill="#ffd84d", width=2)
        left = column * panel.width
        figure.paste(panel, (left, 24))
        ImageDraw.Draw(figure).text((left + 5, 5), filename, fill="black")
        output[filename]["continuous_pieces"] = fragments

    for name, collection in (("heldout_review_area", area), ("heldout_photo_reference", reference)):
        (root / f"{name}.geojson").write_text(json.dumps(collection, indent=2) + "\n")
    (root / "heldout_candidate_segments.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": refined_review_pieces}, indent=2)
        + "\n"
    )
    benchmark = {
        "reference_source": "Photo-traced visible road in a single Centralia crop",
        "distance_from_training_areas_m": round(min(reviewed.distance(calibration_corridor),
                                                   reviewed.distance(dark_calibration)), 2),
        "results": output,
        "tighter_tolerances": sensitivity,
    }
    (root / "heldout_metric_benchmark.json").write_text(json.dumps(benchmark, indent=2) + "\n")
    figure.save(root / "heldout_metric_benchmark.png")


if __name__ == "__main__":
    main()
