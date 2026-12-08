"""
Phase 2: DGMS Haul-Road Rule Engine

Takes a DEM (GeoTIFF) and optionally an orthomosaic, segments haul roads,
extracts centerlines, samples cross-sections at regular intervals, and
checks every measurement against DGMS/CMR 2017 thresholds.

Outputs:
  - flags_report.json: structured violation report with real coordinates
  - road_mask.tif: binary road segmentation raster
  - centerline.geojson: extracted road centerline
"""

import os
import argparse
import hashlib
import yaml
import json
import numpy as np
import rasterio
from rasterio.transform import rowcol, xy
from shapely.geometry import LineString, Point, mapping
from shapely.ops import linemerge, unary_union
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.morphology import skeletonize, binary_dilation, disk, binary_erosion
from skimage.measure import regionprops, label
import networkx as nx
from datetime import datetime

from mine_twin.provenance import Provenance


# ---------------------------------------------------------------------------
# DGMS Rule Engine
# ---------------------------------------------------------------------------

class DGMSRuleEngine:
    """Checks measured values against DGMS/CMR 2017 thresholds from config."""

    def __init__(self, config_path):
        with open(config_path, "rb") as f:
            raw_config = f.read()
        self.config_sha256 = hashlib.sha256(raw_config).hexdigest()
        self.config = yaml.safe_load(raw_config)
        self.rules = self.config['dgms_rules']

    def check_width(self, measured_width_m):
        """Compare width using the configured road arrangement and vehicle width."""
        rule = self.rules["haul_road"]
        formula = rule.get("formula", "default")
        factors = {"default": (3, 5), "one_way": (1, 5), "circular_2024": (2, 3)}
        if formula not in factors:
            raise ValueError(f"Unknown haul-road width formula: {formula}")
        multiplier, offset = factors[formula]
        threshold = multiplier * rule["largest_vehicle_width_m"] + offset
        clause = rule.get("source", f"Configured width formula ({formula})")

        return {
            "compliant": measured_width_m >= threshold,
            "measured": round(measured_width_m, 2),
            "threshold": round(threshold, 2),
            "clause": clause,
        }

    def check_gradient(self, slope_ratio, segment_length_m=None):
        """
        Gradient compliance. slope_ratio = rise/run (e.g., 1/16 = 0.0625).
        Short ramps (< max_ramp_length_m) are allowed steeper gradients.
        """
        max_general = self.rules['gradient']['max_general']
        max_ramp = self.rules['gradient']['max_ramp']
        max_ramp_len = self.rules['gradient']['max_ramp_length_m']

        # Check if this could qualify as a short ramp exception
        is_ramp = (segment_length_m is not None and segment_length_m <= max_ramp_len)

        if is_ramp and slope_ratio <= max_ramp:
            return {
                "compliant": True,
                "measured": round(slope_ratio, 4),
                "threshold": round(max_ramp, 4),
                "clause": self.rules["gradient"].get("source", "Configured short-ramp threshold"),
            }

        return {
            "compliant": slope_ratio <= max_general,
            "measured": round(slope_ratio, 4),
            "threshold": round(max_general, 4),
            "clause": self.rules["gradient"].get("source", "Configured general grade threshold"),
        }

    def check_berm(self, berm_height_m):
        """
        Berm height compliance.
        Reg. 101 CMR 2017: berm height >= 1.0 × largest tyre diameter.
        """
        min_height = (self.rules['berm']['height_min_multiplier_of_tyre_diameter']
                      * self.rules['berm']['largest_tyre_diameter_m'])
        return {
            "compliant": berm_height_m >= min_height,
            "measured": round(berm_height_m, 2),
            "threshold": round(min_height, 2),
            "clause": "Reg. 101 CMR 2017 (Berm height ≥ tyre diameter)",
        }

    def check_corner_visibility(self, sight_distance_m):
        """
        Corner visibility compliance.
        Sight distance >= multiplier × braking distance at design speed.
        """
        multiplier = self.rules['corner_visibility']['min_multiplier_of_braking_distance']
        braking_dist = self.rules['corner_visibility']['braking_distance_at_40kmh_m']
        threshold = multiplier * braking_dist

        return {
            "compliant": sight_distance_m >= threshold,
            "measured": round(sight_distance_m, 2),
            "threshold": round(threshold, 2),
            "clause": f"Sight distance ≥ {multiplier}× braking distance at 40 km/h",
        }


# ---------------------------------------------------------------------------
# DEM-based computations
# ---------------------------------------------------------------------------

def compute_slope(dem_data, transform):
    """
    Compute slope ratio and slope in degrees from a DEM raster.
    Uses numpy gradient with pixel spacing from the affine transform.
    """
    # Pixel size in map units (meters if CRS is projected)
    dx = abs(transform.a)
    dy = abs(transform.e)

    dz_dy, dz_dx = np.gradient(dem_data, dy, dx)
    slope_ratio = np.sqrt(dz_dx ** 2 + dz_dy ** 2)
    slope_deg = np.degrees(np.arctan(slope_ratio))
    return slope_ratio, slope_deg


# ---------------------------------------------------------------------------
# Road segmentation
# ---------------------------------------------------------------------------

def segment_haul_road(dem_data, transform, slope_threshold_deg=8.0, min_area_px=500):
    """
    Segment the haul road from a DEM using slope and morphological filtering.

    Logic:
      1. Compute slope map.
      2. Threshold: road pixels have slope < slope_threshold_deg.
      3. Morphological opening (erosion then dilation) to remove noise.
      4. Connected component analysis — keep components larger than min_area_px.

    Returns:
      road_mask: boolean array, True where road is detected
    """
    _, slope_deg = compute_slope(dem_data, transform)

    # Mask out nodata
    valid = np.isfinite(dem_data) & (dem_data > -9000)

    # Initial threshold
    flat_mask = (slope_deg < slope_threshold_deg) & valid

    # Morphological opening to remove small noise patches
    selem = disk(3)
    cleaned = binary_erosion(flat_mask, selem)
    cleaned = binary_dilation(cleaned, selem)

    # Connected component filtering
    labeled = label(cleaned)
    if labeled.max() == 0:
        print("  WARNING: No flat regions found. Try increasing slope_threshold_deg.")
        return cleaned

    road_mask = np.zeros_like(cleaned)
    for region in regionprops(labeled):
        if region.area >= min_area_px:
            road_mask[labeled == region.label] = True

    num_components = len([r for r in regionprops(label(road_mask)) if r.area > 0])
    total_px = road_mask.sum()
    px_area = abs(transform.a * transform.e)
    print(f"  Road segmentation: {num_components} component(s), "
          f"{total_px} pixels ({total_px * px_area:.0f} m²)")

    return road_mask


# ---------------------------------------------------------------------------
# Road source: where the pipeline is told the roads are
# ---------------------------------------------------------------------------
#
# segment_haul_road() infers roads from shape alone, which on a real pit is a
# weak premise: a haul road, the pit floor, every bench top and every dump
# platform are all flat, so a slope threshold cannot separate them. On real
# survey data it returned 11 disconnected components totalling 13 779 m², most
# of it open pit floor, and the skeleton of that blob is a medial axis rather
# than any road.
#
# The reliable fix is not a better threshold — it is better input. Where the
# client holds a surveyed road alignment, a mine plan, or fleet GPS traces,
# that is ground truth and should override inference entirely. These loaders
# make the road source pluggable so it can.

def road_mask_from_raster(path, reference):
    """Use a road mask supplied as a raster, resampled onto the DEM grid."""
    from rasterio.warp import reproject, Resampling

    with rasterio.open(path) as src:
        data = (src.read(1, masked=True).filled(0) > 0).astype(np.uint8)
        if (src.shape == reference.shape
                and src.transform == reference.transform
                and src.crs == reference.crs):
            mask = data > 0
        else:
            if src.crs is None or reference.crs is None:
                raise ValueError("Resampling a road mask requires a CRS for both rasters.")
            out = np.zeros(reference.shape, dtype=data.dtype)
            reproject(
                source=data, destination=out,
                src_transform=src.transform, src_crs=src.crs,
                dst_transform=reference.transform, dst_crs=reference.crs,
                resampling=Resampling.nearest,
            )
            mask = out > 0

    print(f"  Road mask loaded from raster: {path}")
    print(f"  {int(mask.sum())} road pixels "
          f"({mask.sum() * abs(reference.transform.a * reference.transform.e):.0f} m²)")
    return mask


def road_mask_from_vector(path, reference, buffer_m=0.0):
    """
    Rasterise supplied road geometry onto the DEM grid.

    Polygons are used as given. Line geometry (a centreline alignment) is
    buffered by `buffer_m` to form a corridor — supply half the expected road
    width, or leave it at zero and pass the same file as --road_centerline to
    measure width from the DEM instead.
    """
    import json as _json
    from rasterio.features import rasterize
    from shapely.geometry import shape as shapely_shape

    with open(path) as f:
        gj = _json.load(f)

    features = gj.get("features", [gj])
    geoms = []
    for feat in features:
        geom = shapely_shape(feat.get("geometry", feat))
        if geom.geom_type in ("LineString", "MultiLineString") and buffer_m > 0:
            geom = geom.buffer(buffer_m)
        geoms.append(geom)

    if not geoms:
        raise ValueError(f"No geometry found in {path}")

    mask = rasterize(
        [(g, 1) for g in geoms],
        out_shape=reference.shape,
        transform=reference.transform,
        fill=0,
        dtype='uint8',
    ).astype(bool)

    print(f"  Road mask rasterised from vector: {path} "
          f"({len(geoms)} feature(s), buffer {buffer_m} m)")
    print(f"  {int(mask.sum())} road pixels "
          f"({mask.sum() * abs(reference.transform.a * reference.transform.e):.0f} m²)")
    return mask


def centerline_from_vector(path):
    """
    Use a supplied road alignment directly, skipping skeletonisation.

    This is the highest-confidence source available: the centreline is the
    surveyed one rather than the medial axis of whatever happened to be flat.
    """
    import json as _json
    from shapely.geometry import shape as shapely_shape

    with open(path) as f:
        gj = _json.load(f)

    features = gj.get("features", [gj])
    lines = []
    for feat in features:
        geom = shapely_shape(feat.get("geometry", feat))
        if geom.geom_type == "LineString":
            lines.append(geom)
        elif geom.geom_type == "MultiLineString":
            lines.extend(geom.geoms)

    if not lines:
        raise ValueError(f"No LineString geometry found in {path}")

    merged = linemerge(lines) if len(lines) > 1 else lines[0]
    if merged.geom_type == "MultiLineString":
        # Disjoint alignment — measure the longest continuous run.
        merged = max(merged.geoms, key=lambda g: g.length)
        print("  NOTE: supplied alignment is discontinuous; "
              "using the longest continuous run.")

    print(f"  Centerline loaded from {path}: {merged.length:.1f} m")
    return merged


def resolve_road_source(args, dem_data, src):
    """
    Pick the road source, most authoritative first, and say which was used.

    Returns (road_mask, supplied_centerline_or_None, provenance_string).
    """
    centerline = (centerline_from_vector(args.road_centerline)
                  if args.road_centerline else None)
    if args.road_mask_in:
        return (road_mask_from_raster(args.road_mask_in, src),
                centerline, f"supplied_raster:{args.road_mask_in}")

    if args.road_polygons:
        return (road_mask_from_vector(args.road_polygons, src,
                                      buffer_m=args.road_buffer),
                centerline, f"supplied_vector:{args.road_polygons}")

    if getattr(args, "road_model", None):
        from mine_twin.image_roads import predict_survey_crop
        if not args.ortho:
            raise ValueError("--road-model requires --ortho")
        mask = predict_survey_crop(args.road_model, args.ortho, src)
        return mask & np.isfinite(dem_data), centerline, f"inferred_from_rgb:{args.road_model}"

    if args.road_centerline:
        # Still need a surface mask to measure width against. Buffer the
        # supplied alignment generously and intersect with flat ground, so
        # width is bounded by terrain rather than by the buffer itself.
        corridor = road_mask_from_vector(
            args.road_centerline, src,
            buffer_m=max(args.road_buffer, 30.0))
        flat = segment_haul_road(dem_data, src.transform,
                                 slope_threshold_deg=args.slope_threshold,
                                 min_area_px=0)
        return (corridor & flat, centerline,
                f"supplied_centerline:{args.road_centerline}")

    print("  NOTE: no road geometry supplied — falling back to slope inference.")
    print("  On a real pit this cannot separate a haul road from the pit floor")
    print("  or a bench top. Supply --road_polygons or --road_centerline when")
    print("  a surveyed alignment or mine plan is available.")
    return (segment_haul_road(dem_data, src.transform,
                              slope_threshold_deg=args.slope_threshold),
            None, f"inferred_from_slope:<{args.slope_threshold}deg")


# ---------------------------------------------------------------------------
# Centerline extraction
# ---------------------------------------------------------------------------

def skeleton_to_graph(skeleton):
    """
    Convert a binary skeleton image to a NetworkX graph.
    Each skeleton pixel becomes a node; 8-connected neighbors become edges.
    """
    G = nx.Graph()
    rows, cols = np.where(skeleton)

    # Create a set for fast lookup
    pixel_set = set(zip(rows.tolist(), cols.tolist()))

    for r, c in pixel_set:
        G.add_node((r, c))
        # Check 8-connected neighbors
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
                if dr == 0 and dc == 0:
                    continue
                neighbor = (r + dr, c + dc)
                if neighbor in pixel_set:
                    # Edge weight = Euclidean distance (1.0 or sqrt(2))
                    weight = np.sqrt(dr ** 2 + dc ** 2)
                    G.add_edge((r, c), neighbor, weight=weight)

    return G


def extract_centerline(road_mask, transform, min_branch_length_px=20):
    """
    Extract the road centerline as a Shapely LineString in map coordinates.

    Steps:
      1. Skeletonize the road mask.
      2. Build a pixel-graph from the skeleton.
      3. Estimate the weighted diameter of the largest connected component.
      4. Convert pixel coordinates to map coordinates via the affine transform.

    Returns:
      LineString in CRS coordinates, or None if extraction fails.
    """
    skeleton = skeletonize(road_mask)
    skeleton_px = skeleton.sum()
    if skeleton_px < 10:
        print("  WARNING: Skeleton too small to extract centerline.")
        return None

    print(f"  Skeleton: {skeleton_px} pixels")

    G = skeleton_to_graph(skeleton)
    if len(G) == 0:
        return None

    # Get largest connected component
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    main_component = G.subgraph(components[0]).copy()

    return component_centerline(main_component, transform)


def component_centerline(main_component, transform):
    """Estimate the principal path of one connected skeleton component."""
    # Two weighted sweeps give the diameter on a tree and an
    # approximation on skeletons with loops.
    tips = sorted(n for n, degree in main_component.degree if degree == 1)
    candidates = tips if len(tips) >= 2 else sorted(main_component.nodes)
    distances = nx.single_source_dijkstra_path_length(main_component, candidates[0])
    start = max(candidates, key=distances.__getitem__)
    distances = nx.single_source_dijkstra_path_length(main_component, start)
    end = max(candidates, key=distances.__getitem__)
    path_pixels = nx.shortest_path(main_component, start, end, weight="weight")

    # Subsample the path to reduce point count (every 3rd pixel)
    path_pixels = path_pixels[:-1:3] + [path_pixels[-1]]

    # Convert pixel (row, col) to map (x, y)
    coords = []
    for r, c in path_pixels:
        map_x, map_y = xy(transform, r, c)
        coords.append((map_x, map_y))

    if len(coords) < 2:
        return None

    centerline = LineString(coords)
    print(f"  Centerline length: {centerline.length:.1f} m ({len(coords)} vertices)")
    return centerline

def extract_candidate_centerlines(road_mask, transform, minimum_length_m=25.0):
    """Trace one candidate per connected component in a projected metre grid."""
    graph = skeleton_to_graph(skeletonize(road_mask))
    for nodes in sorted(nx.connected_components(graph), key=len, reverse=True):
        if len(nodes) < 10:
            continue
        line = component_centerline(graph.subgraph(nodes), transform)
        if line is not None and line.length >= minimum_length_m:
            yield line



# ---------------------------------------------------------------------------
# Cross-section analysis
# ---------------------------------------------------------------------------

def sample_cross_sections(centerline, dem_data, road_mask, transform,
                          interval_m=10.0, cross_width_m=50.0, step_m=0.5):
    """
    Sample cross-sections perpendicular to the centerline at regular intervals.

    For each cross-section:
      - Cast a line perpendicular to the centerline direction.
      - Walk outward from the center in both directions.
      - Find where the road mask ends → that gives the measured road width.
      - Sample DEM elevations along the cross-section for berm detection.

    Returns:
      List of dicts, each containing:
        - station_m: distance along centerline
        - center_xy: (x, y) of the cross-section center
        - width_m: measured road width
        - left_berm_height_m: height of left edge above road surface
        - right_berm_height_m: height of right edge above road surface
        - gradient: local slope ratio at this station
    """
    results = []
    previous_station = None
    previous_elev = None
    total_length = centerline.length
    pixel_spacing = np.linalg.svd(
        [[transform.a, transform.b], [transform.d, transform.e]], compute_uv=False
    )[-1]
    if not np.isfinite(pixel_spacing) or pixel_spacing <= 0:
        raise ValueError("The DEM must have a finite, nondegenerate grid.")

    if total_length < interval_m:
        print("  WARNING: Centerline shorter than sampling interval.")
        return results

    num_samples = int(total_length / interval_m)

    for i in range(num_samples + 1):
        station = i * interval_m
        if station > total_length:
            break

        # Point on centerline at this station
        center_pt = centerline.interpolate(station)

        # Get tangent direction (use a small offset for finite difference)
        delta = min(2.0, total_length - station, station) or 1.0
        pt_back = centerline.interpolate(max(0, station - delta))
        pt_fwd = centerline.interpolate(min(total_length, station + delta))

        tangent = np.array([pt_fwd.x - pt_back.x, pt_fwd.y - pt_back.y])
        tangent_len = np.linalg.norm(tangent)
        if tangent_len < 1e-9:
            continue
        tangent = tangent / tangent_len

        # Normal (perpendicular) direction — rotate tangent 90°
        normal = np.array([-tangent[1], tangent[0]])

        # Walk along the normal in both directions, sampling road mask
        half_width = cross_width_m / 2.0
        num_steps = int(half_width / step_m)

        center_row, center_col = rowcol(transform, center_pt.x, center_pt.y)

        # Sample in both directions
        left_width = 0.0
        right_width = 0.0
        road_elevations = []
        left_edge_elev = None
        right_edge_elev = None
        center_elev = None
        edges_found = 0

        for direction, sign in [("left", -1), ("right", 1)]:
            for s in range(1, num_steps + 1):
                dist = s * step_m * sign
                sample_x = center_pt.x + normal[0] * dist
                sample_y = center_pt.y + normal[1] * dist

                try:
                    sr, sc = rowcol(transform, sample_x, sample_y)
                except Exception:
                    break

                # Bounds check
                if sr < 0 or sr >= dem_data.shape[0] or sc < 0 or sc >= dem_data.shape[1]:
                    break

                if not np.isfinite(dem_data[sr, sc]):
                    break
                if road_mask[sr, sc]:
                    if direction == "left":
                        left_width = abs(dist)
                    else:
                        right_width = abs(dist)
                    road_elevations.append(dem_data[sr, sc])
                else:
                    # We've hit the road edge — record the edge elevation for berm
                    edge_elev = dem_data[sr, sc]
                    # Estimate the boundary halfway between the last road
                    # sample and the first non-road sample.
                    edge_distance = abs(dist) - step_m / 2
                    if direction == "left":
                        left_width = edge_distance
                        left_edge_elev = edge_elev
                    else:
                        right_width = edge_distance
                        right_edge_elev = edge_elev
                    edges_found += 1
                    break

        # Center elevation
        if (0 <= center_row < dem_data.shape[0] and
                0 <= center_col < dem_data.shape[1] and
                road_mask[center_row, center_col] and
                np.isfinite(dem_data[center_row, center_col])):
            center_elev = float(dem_data[center_row, center_col])

        total_width = (
            left_width + right_width
            if edges_found == 2 and center_elev is not None else None
        )

        # Compute berm heights (edge elevation - road surface elevation)
        road_surface_elev = np.nanmean(road_elevations) if road_elevations else center_elev
        left_berm = 0.0
        right_berm = 0.0

        if left_edge_elev is not None and road_surface_elev is not None:
            left_berm = max(0.0, left_edge_elev - road_surface_elev)
        if right_edge_elev is not None and road_surface_elev is not None:
            right_berm = max(0.0, right_edge_elev - road_surface_elev)

        # Compute local gradient along centerline
        gradient = None
        grade_start_m = None
        if previous_elev is not None and center_elev is not None:
            run = station - previous_station
            subdivisions = int(np.ceil(2 * run / pixel_spacing))
            covered = True
            for sample in np.linspace(previous_station, station, subdivisions + 1)[1:-1]:
                point = centerline.interpolate(sample)
                row, col = rowcol(transform, point.x, point.y)
                if not (0 <= row < dem_data.shape[0] and 0 <= col < dem_data.shape[1]
                        and road_mask[row, col] and np.isfinite(dem_data[row, col])):
                    covered = False
                    break
            if covered:
                gradient = abs(center_elev - previous_elev) / run
                grade_start_m = previous_station

        results.append({
            "station_m": station,
            "center_xy": (round(center_pt.x, 3), round(center_pt.y, 3)),
            "center_elev": round(center_elev, 3) if center_elev is not None else None,
            "width_m": round(total_width, 2) if total_width is not None else None,
            "left_berm_height_m": round(left_berm, 2),
            "right_berm_height_m": round(right_berm, 2),
            "gradient": round(gradient, 4) if gradient is not None else None,
            "grade_start_m": grade_start_m,
        })
        previous_station, previous_elev = station, center_elev

    print(f"  Sampled {len(results)} cross-sections at {interval_m}m intervals")
    return results


def compute_sight_distances(centerline, interval_m=10.0):
    """
    Estimate sight distance at each station along the centerline.

    Uses the radius of curvature: at sharp curves, the sight distance
    is limited. For straight segments, sight distance is effectively infinite.

    This is a simplified 2D horizontal analysis. A full implementation would
    also consider vertical curves and obstructions from the DEM.

    Returns:
      List of (station_m, sight_distance_m) tuples.
    """
    results = []
    total_length = centerline.length
    sample_dist = interval_m

    for station in np.arange(0, total_length, sample_dist):
        # Compute radius of curvature using 3 points
        d = min(5.0, station, total_length - station)
        if d < 1.0:
            results.append((round(station, 1), float('inf')))
            continue

        p0 = centerline.interpolate(max(0, station - d))
        p1 = centerline.interpolate(station)
        p2 = centerline.interpolate(min(total_length, station + d))

        # Three-point curvature estimation
        ax, ay = p0.x, p0.y
        bx, by = p1.x, p1.y
        cx, cy = p2.x, p2.y

        # Area of triangle × 4 = |cross product|
        cross = abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay))

        ab = np.sqrt((bx - ax) ** 2 + (by - ay) ** 2)
        bc = np.sqrt((cx - bx) ** 2 + (cy - by) ** 2)
        ac = np.sqrt((cx - ax) ** 2 + (cy - ay) ** 2)

        if cross < 1e-9 or ab < 1e-9 or bc < 1e-9 or ac < 1e-9:
            # Effectively straight
            results.append((round(station, 1), float('inf')))
            continue

        # Radius of curvature = (ab * bc * ac) / (4 * area)
        radius = (ab * bc * ac) / (2 * cross)

        # Sight distance approximation for a curve:
        # SD ≈ sqrt(2 * R * lane_offset), but simplified as R for ranking
        # In practice, sight distance on a curve ≈ R * theta where theta depends on
        # the clearance from the inside edge. We use R as a proxy.
        sight_distance = radius  # Simplified — conservative for sharp curves

        results.append((round(station, 1), round(sight_distance, 1)))

    return results


# ---------------------------------------------------------------------------
# Flag generation
# ---------------------------------------------------------------------------

def generate_flags(cross_sections, sight_distances, rule_engine, transform,
                   centerline, prov, screening_reasons=()):
    """
    Run all DGMS checks against the measured cross-section data.

    Return every evaluated comparison with its measurement and evidence status.
    """
    flags = []
    timestamp = datetime.utcnow().isoformat()

    sight_lookup = {sd[0]: sd[1] for sd in sight_distances}

    def record(check, station, cx, cy, result, unit):
        """Build and classify one check result."""
        entry = {
            "violation_type": check,
            "station_m": station,
            "measured_value": result["measured"],
            "unit": unit,
            "threshold": result["threshold"],
            "dgms_clause": result["clause"],
            "location": {"x": cx, "y": cy},
            "timestamp": timestamp,
        }
        prov.annotate(entry, check, result["compliant"])
        reasons = list(screening_reasons)
        if check == "corner_visibility":
            reasons.append("curvature_proxy_lacks_obstruction_analysis")
        if check.startswith("berm_height_"):
            reasons.append("edge_elevation_proxy_lacks_berm_profile")
        if reasons:
            entry["status"] = "INDETERMINATE"
            entry["blocked_by"] = entry.get("blocked_by", []) + reasons
            entry.pop("provisional_verdict", None)
        return entry

    for cs in cross_sections:
        station = cs["station_m"]
        cx, cy = cs["center_xy"]
        checks = []

        # --- Width ---
        if cs["width_m"] is not None and cs["width_m"] > 0:
            checks.append(("haul_road_width",
                           rule_engine.check_width(cs["width_m"]), "m"))

        # --- Gradient ---
        # The one haul-road check that survives an unsurveyed model: rise/run
        # is a ratio, so a uniform scaling leaves it unchanged.
        if cs["gradient"] is not None:
            checks.append(("gradient",
                           rule_engine.check_gradient(cs["gradient"]), "rise/run"))

        # --- Berms, both sides ---
        for side in ("left", "right"):
            checks.append((f"berm_height_{side}",
                           rule_engine.check_berm(cs[f"{side}_berm_height_m"]), "m"))

        # --- Corner visibility ---
        sight_dist = sight_lookup.get(round(station, 1), float('inf'))
        if sight_dist != float('inf'):
            checks.append(("corner_visibility",
                           rule_engine.check_corner_visibility(sight_dist), "m"))

        for check, result, unit in checks:
            entry = record(check, station, cx, cy, result, unit)
            if check == "gradient":
                entry["grade_start_m"] = cs.get("grade_start_m")
            flags.append(entry)

    return flags


def summarise(flags):
    """Counts by status and by check, for the console and the report header."""
    by_status, by_type = {}, {}
    for f in flags:
        by_status[f["status"]] = by_status.get(f["status"], 0) + 1
        key = (f["violation_type"], f["status"])
        by_type[key] = by_type.get(key, 0) + 1
    return by_status, by_type


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_road_mask(road_mask, src_dataset, output_path):
    """Save road mask as a single-band GeoTIFF."""
    meta = src_dataset.meta.copy()
    meta.update(dtype='uint8', count=1, nodata=0)
    with rasterio.open(output_path, 'w', **meta) as dst:
        dst.write(road_mask.astype(np.uint8), 1)
    print(f"  Road mask saved to {output_path}")


def save_centerline_geojson(centerline, output_path):
    """Save centerline as a GeoJSON file."""
    feature = {
        "type": "Feature",
        "geometry": mapping(centerline),
        "properties": {"type": "haul_road_centerline"},
    }
    geojson = {"type": "FeatureCollection", "features": [feature]}
    with open(output_path, 'w') as f:
        json.dump(geojson, f, indent=2)
    print(f"  Centerline saved to {output_path}")


def candidate_keep_indices(lines, overlap_distance_m):
    """Keep lines adding at least 5% of their length, capped at 10 m."""
    kept = []
    buffers = []
    for index, line in enumerate(lines):
        if line.difference(unary_union(buffers)).length >= min(10, .05 * line.length):
            kept.append(index)
            buffers.append(line.buffer(overlap_distance_m))
    return kept


def save_candidate_routes(masks, transform, crs, output_path, minimum_length_m,
                          overlap_distance_m=0):
    """Export WGS84 candidates, appending supplemental contrast lines."""
    from rasterio.warp import transform_geom

    lines = sorted(((line, method) for method, mask in masks.items()
                    for line in extract_candidate_centerlines(mask, transform, minimum_length_m)),
                   key=lambda item: (item[1] == "dark_contrast", -item[0].length))
    if overlap_distance_m:
        retained = candidate_keep_indices([line for line, _ in lines], overlap_distance_m)
        lines = [lines[index] for index in retained]
    features = [
        {"type": "Feature",
         "geometry": transform_geom(crs, "EPSG:4326", mapping(line)),
         "properties": {"length_rank": rank, "length_m": round(line.length, 2),
                        "status": "candidate_for_review", "method": method}}
        for rank, (line, method) in enumerate(lines, 1)
    ]
    with open(output_path, "w", encoding="utf-8") as stream:
        json.dump({"type": "FeatureCollection", "features": features}, stream,
                  indent=2, allow_nan=False)
    return len(features)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 2: DGMS Haul-Road Rule Engine"
    )
    parser.add_argument("--config", default="config/config.yaml",
                        help="Path to config file")
    parser.add_argument("--dem", required=True,
                        help="Path to input DEM GeoTIFF (from Phase 1)")
    parser.add_argument("--ortho", default=None,
                        help="Path to orthomosaic GeoTIFF (optional)")
    parser.add_argument("--output", default="flags_report.json",
                        help="Output JSON report path")
    parser.add_argument("--road_mask_out", default="road_mask.tif",
                        help="Output road mask GeoTIFF path")
    parser.add_argument("--centerline_out", default="centerline.geojson",
                        help="Output centerline GeoJSON path")
    parser.add_argument("--cross_section_interval", type=float, default=10.0,
                        help="Interval between cross-sections in meters (default: 10)")
    parser.add_argument("--slope_threshold", type=float, default=8.0,
                        help="Max slope in degrees for road segmentation "
                             "(default: 8). Only used when no road geometry "
                             "is supplied.")

    road = parser.add_argument_group(
        "road source",
        "Where to get the road surface. Supplied geometry always beats "
        "inference from slope — see resolve_road_source().")
    road.add_argument("--road-model", help="Trusted locally trained RGB road model for a survey crop")
    road.add_argument("--road_mask_in", default=None,
                      help="Existing road mask raster; resampled onto the DEM grid")
    road.add_argument("--road_polygons", default=None,
                      help="GeoJSON road polygons (e.g. from a mine plan)")
    road.add_argument("--road_centerline", default=None,
                      help="GeoJSON road alignment; used as the centreline "
                           "directly instead of skeletonising a mask")
    road.add_argument("--road_buffer", type=float, default=0.0,
                      help="Metres to buffer supplied line geometry into a "
                           "corridor (default: 0)")
    road.add_argument("--centerline-clearance-m", type=float, default=0.0,
                      help="Minimum distance from mask edges when extracting the centreline")
    road.add_argument("--candidate-routes-out",
                      help="Export a candidate centreline for each connected road-mask component")
    road.add_argument("--candidate-min-length-m", type=float, default=25.0,
                      help="Minimum output candidate length in metres (default: 25)")
    road.add_argument("--candidate-secondary-model",
                      help="Second U-Net checkpoint for the combined candidate route export")
    road.add_argument("--candidate-dark-contrast", action="store_true",
                      help="Add experimental dark-strip candidates for photo review (0.6 m imagery grid)")
    road.add_argument("--candidate-dark-area",
                      help="WGS84 GeoJSON review polygons limiting the dark-contrast search")
    road.add_argument("--candidate-smoothing-m", type=float, default=4.0,
                      help="Gaussian smoothing scale for the additional candidate pass (default: 4 m)")
    road.add_argument("--candidate-overlap-m", type=float, default=0,
                      help="Suppress near-duplicate candidate lines within this distance in metres")
    args = parser.parse_args()
    if args.candidate_dark_area and not args.candidate_dark_contrast:
        parser.error("--candidate-dark-area requires --candidate-dark-contrast")
    if args.candidate_dark_contrast and not args.candidate_secondary_model:
        parser.error("--candidate-dark-contrast requires --candidate-secondary-model")
    if not np.isfinite(args.candidate_overlap_m) or args.candidate_overlap_m < 0:
        parser.error("--candidate-overlap-m must be finite and nonnegative")
    if args.candidate_overlap_m and not args.candidate_routes_out:
        parser.error("--candidate-overlap-m requires --candidate-routes-out")
    if args.candidate_secondary_model:
        if (not args.candidate_routes_out or not args.ortho or not args.road_model
                or not all(path.endswith(".pth") for path in
                           (args.road_model, args.candidate_secondary_model))
                or args.road_mask_in or args.road_polygons):
            parser.error("--candidate-secondary-model requires two .pth road models, --ortho and --candidate-routes-out")
        if not np.isfinite(args.candidate_smoothing_m) or args.candidate_smoothing_m <= 0:
            parser.error("--candidate-smoothing-m must be finite and positive")
    if not np.isfinite(args.candidate_min_length_m) or args.candidate_min_length_m <= 0:
        parser.error("--candidate-min-length-m must be finite and positive")
    if args.candidate_routes_out:
        paths = [args.output, args.road_mask_out, args.centerline_out, args.dem,
                 args.ortho, args.config, args.road_mask_in, args.road_centerline,
                 args.road_polygons, args.road_model, args.candidate_secondary_model,
                 args.candidate_dark_area]
        if any(path and os.path.realpath(path) == os.path.realpath(args.candidate_routes_out)
               for path in paths):
            parser.error("--candidate-routes-out needs its own output path")
    if not np.isfinite(args.centerline_clearance_m) or args.centerline_clearance_m < 0:
        parser.error("--centerline-clearance-m must be finite and nonnegative")
    if args.centerline_clearance_m and args.road_centerline:
        parser.error("--centerline-clearance-m requires an inferred centreline")

    print("=" * 60)
    print("Phase 2: DGMS Haul-Road Rule Engine")
    print("=" * 60)

    # Validate inputs
    if not os.path.exists(args.dem):
        raise FileNotFoundError(f"DEM not found: {args.dem}")

    engine = DGMSRuleEngine(args.config)

    with rasterio.open(args.dem) as src:
        dem_data = src.read(1, masked=True).astype(np.float64).filled(np.nan)
        transform = src.transform
        crs = src.crs
        if crs and (not crs.is_projected or crs.linear_units_factor[1] != 1.0):
            parser.error("Road measurement requires a projected CRS in metres.")

        print(f"\nDEM: {args.dem}")
        print(f"  Shape: {dem_data.shape}")
        print(f"  CRS: {crs}")
        print(f"  Pixel size: {abs(transform.a):.3f} × {abs(transform.e):.3f} m")

        # --- Step 1: Road surface ---
        print("\n[1/5] Resolving road surface...")
        road_mask, supplied_centerline, road_source = resolve_road_source(
            args, dem_data, src
        )
        if args.candidate_routes_out:
            if crs is None:
                parser.error("--candidate-routes-out requires a projected metre CRS")
            masks = {"road_mask": road_mask}
            if args.candidate_secondary_model:
                from mine_twin.image_roads import predict_survey_crop

                scores = (predict_survey_crop(args.road_model, args.ortho, src, road_score=True)
                          + predict_survey_crop(args.candidate_secondary_model, args.ortho, src,
                                                road_score=True)) / 2
                valid = np.isfinite(scores) & np.isfinite(dem_data)
                sigma = (args.candidate_smoothing_m / np.hypot(transform.b, transform.e),
                         args.candidate_smoothing_m / np.hypot(transform.a, transform.d))
                support = gaussian_filter(valid.astype(np.float32), sigma)
                smoothed = gaussian_filter(np.where(valid, scores, 0), sigma)
                masks = {"mean_score": valid & (scores >= .5),
                         "smoothed_mean_score": valid & (smoothed >= .5 * support)}
                if args.candidate_dark_contrast:
                    from mine_twin.image_roads import contrast_review_mask, dark_road_mask

                    masks["dark_contrast"] = valid & dark_road_mask(
                        args.ortho, src, masks["mean_score"]
                    )
                    if args.candidate_dark_area:
                        try:
                            masks["dark_contrast"] &= contrast_review_mask(
                                args.candidate_dark_area, src
                            )
                        except (OSError, ValueError) as error:
                            parser.error(str(error))
            count = save_candidate_routes(masks, transform, crs, args.candidate_routes_out,
                                          args.candidate_min_length_m, args.candidate_overlap_m)
            print(f"  Exported {count} candidate routes to {args.candidate_routes_out}")
        save_road_mask(road_mask, src, args.road_mask_out)

        # --- Step 2: Centerline ---
        print("\n[2/5] Establishing centerline...")
        if supplied_centerline is not None:
            centerline = supplied_centerline
        else:
            alignment_mask = road_mask
            if args.centerline_clearance_m:
                if crs is None:
                    parser.error("--centerline-clearance-m requires a projected metre CRS")
                pixel_size = (np.hypot(transform.b, transform.e),
                              np.hypot(transform.a, transform.d))
                padded = np.pad(road_mask, 1)
                clearance = distance_transform_edt(padded, sampling=pixel_size)[1:-1, 1:-1]
                alignment_mask = clearance > args.centerline_clearance_m
            centerline = extract_centerline(alignment_mask, transform)
        if centerline is None:
            print("ERROR: Could not establish a centerline. Aborting.")
            return

        save_centerline_geojson(centerline, args.centerline_out)

        # --- Step 3: Cross-section sampling ---
        print("\n[3/5] Sampling cross-sections...")
        cross_sections = sample_cross_sections(
            centerline, dem_data, road_mask, transform,
            interval_m=args.cross_section_interval
        )

        # --- Step 4: Sight distance analysis ---
        print("\n[4/5] Computing sight distances at curves...")
        sight_distances = compute_sight_distances(
            centerline, interval_m=args.cross_section_interval
        )

        # --- Step 5: DGMS compliance checks ---
        print("\n[5/5] Running DGMS compliance checks...")
        prov = Provenance(dem_path=args.dem, config=engine.config)
        screening_reasons = []
        if crs is None:
            screening_reasons.append("unknown_coordinate_reference")
        if not prov.scale_surveyed:
            screening_reasons.append("survey_orientation_and_scale_unverified")
        if road_source.startswith("inferred_from_rgb:"):
            screening_reasons.append("image_road_boundaries_unverified")
        if road_source.startswith(("inferred_from_slope:", "supplied_centerline:")):
            screening_reasons.append("road_boundaries_inferred_from_terrain")
        rule_review = engine.config.get("rule_review") or {}
        if not all(isinstance(rule_review.get(key), str) and rule_review[key].strip()
                   for key in ("applicable_source", "reviewed_by", "reviewed_on")):
            screening_reasons.append("site_rule_applicability_unverified")
        flags = generate_flags(
            cross_sections, sight_distances, engine, transform, centerline, prov,
            screening_reasons=screening_reasons,
        )

    # --- Output ---
    class NumpyEncoder(json.JSONEncoder):
        """Handle numpy types in JSON serialization."""
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    by_status, by_type = summarise(flags)
    measurement_coverage = {
        "width": {
            "measured": sum(row["width_m"] is not None for row in cross_sections),
            "unmeasured_stations_m": [
                row["station_m"] for row in cross_sections if row["width_m"] is None
            ],
        },
        "grade": {
            "measured": sum(row["gradient"] is not None for row in cross_sections),
            "unmeasured_end_stations_m": [
                row["station_m"] for row in cross_sections[1:] if row["gradient"] is None
            ],
        },
    }
    provenance = prov.as_dict()
    provenance.pop("certifiable_checks", None)
    provenance.pop("blocked_checks", None)
    provenance["screening_reasons"] = screening_reasons

    report = {
        "rule_configuration": {
            "path": args.config,
            "sha256": engine.config_sha256,
            "settings": engine.rules,
            "review": rule_review,
        },
        "survey_dem": args.dem,
        "crs": str(crs) if crs else "unknown",
        "road_source": road_source,
        "alignment_source": args.road_centerline or "skeletonized_road_mask",
        "centerline_clearance_m": args.centerline_clearance_m,
        "provenance": provenance,
        "centerline_length_m": round(float(centerline.length), 1),
        "num_cross_sections": len(cross_sections),
        "measurement_coverage": measurement_coverage,
        "num_flagged": by_status.get("FLAGGED", 0),
        "num_compliant": by_status.get("COMPLIANT", 0),
        "num_indeterminate": by_status.get("INDETERMINATE", 0),
        "results": flags,
        "cross_sections": cross_sections,
    }

    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)

    print(f"\n{'=' * 60}")
    print(f"Analysis complete.")
    print(f"  Road source:            {road_source}")
    print(f"  Cross-sections sampled: {len(cross_sections)}")
    print(f"  FLAGGED (breaches):     {by_status.get('FLAGGED', 0)}")
    print(f"  INDETERMINATE:          {by_status.get('INDETERMINATE', 0)}")
    print(f"  COMPLIANT:              {by_status.get('COMPLIANT', 0)}")
    print(f"  Report:                 {args.output}")
    print(f"  Road mask:              {args.road_mask_out}")
    print(f"  Centerline:             {args.centerline_out}")
    print(f"{'=' * 60}\n")

    if screening_reasons:
        print("  Screening only: " + ", ".join(screening_reasons))

    if by_type:
        print("\nResults by check:")
        for (vtype, status) in sorted(by_type):
            print(f"  {vtype:22s} {status:14s} {by_type[(vtype, status)]}")


if __name__ == "__main__":
    main()
