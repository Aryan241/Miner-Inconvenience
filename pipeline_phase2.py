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
import yaml
import json
import numpy as np
import rasterio
from rasterio.transform import rowcol, xy
from shapely.geometry import LineString, Point, mapping
from shapely.ops import linemerge
from skimage.morphology import skeletonize, binary_dilation, disk, binary_erosion
from skimage.measure import regionprops, label
import networkx as nx
from datetime import datetime


# ---------------------------------------------------------------------------
# DGMS Rule Engine
# ---------------------------------------------------------------------------

class DGMSRuleEngine:
    """Checks measured values against DGMS/CMR 2017 thresholds from config."""

    def __init__(self, config_path):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        self.rules = self.config['dgms_rules']

    def check_width(self, measured_width_m):
        """
        Haul road width compliance.
        Default formula (Reg. 101 CMR 2017): minimum width = 3 × largest_vehicle_width + 5m
        Circular 2024 formula: minimum width = 2 × largest_vehicle_width + 3m
        """
        formula = self.rules['haul_road'].get('formula', 'default')
        w_max = self.rules['haul_road']['largest_vehicle_width_m']

        if formula == 'circular_2024':
            threshold = 2 * w_max + 3.0
            clause = "2024 SOMA Circular"
        else:
            threshold = 3 * w_max + 5.0
            clause = "Reg. 101 of CMR 2017"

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
                "clause": f"Reg. 101 CMR 2017 (Ramp exception, segment {segment_length_m:.0f}m ≤ {max_ramp_len:.0f}m)",
            }

        return {
            "compliant": slope_ratio <= max_general,
            "measured": round(slope_ratio, 4),
            "threshold": round(max_general, 4),
            "clause": "Reg. 101 CMR 2017 (General gradient limit 1 in 16)",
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
      3. Find the longest path (diameter) of the largest connected component.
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

    # Find two endpoints: nodes with degree 1 (tips of the skeleton)
    endpoints = [n for n in main_component.nodes() if main_component.degree(n) == 1]

    if len(endpoints) < 2:
        # No clear endpoints — pick two most distant nodes
        # Use a BFS-based diameter approximation
        start = list(main_component.nodes())[0]
        lengths = nx.single_source_shortest_path_length(main_component, start)
        far1 = max(lengths, key=lengths.get)
        lengths2 = nx.single_source_shortest_path_length(main_component, far1)
        far2 = max(lengths2, key=lengths2.get)
        endpoints = [far1, far2]

    # Shortest path between the two most distant endpoints = the main centerline
    try:
        path_pixels = nx.shortest_path(
            main_component, endpoints[0], endpoints[-1], weight='weight'
        )
    except nx.NetworkXNoPath:
        print("  WARNING: No path found between skeleton endpoints.")
        return None

    # Subsample the path to reduce point count (every 3rd pixel)
    path_pixels = path_pixels[::3] + [path_pixels[-1]]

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
    total_length = centerline.length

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

        for direction, sign in [("left", -1), ("right", 1)]:
            found_edge = False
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

                if road_mask[sr, sc]:
                    if direction == "left":
                        left_width = abs(dist)
                    else:
                        right_width = abs(dist)
                    road_elevations.append(dem_data[sr, sc])
                else:
                    # We've hit the road edge — record the edge elevation for berm
                    edge_elev = dem_data[sr, sc]
                    if direction == "left":
                        left_edge_elev = edge_elev
                    else:
                        right_edge_elev = edge_elev
                    found_edge = True
                    break

        # Center elevation
        if (0 <= center_row < dem_data.shape[0] and
                0 <= center_col < dem_data.shape[1]):
            center_elev = float(dem_data[center_row, center_col])

        total_width = left_width + right_width

        # Compute berm heights (edge elevation - road surface elevation)
        road_surface_elev = np.nanmean(road_elevations) if road_elevations else center_elev
        left_berm = 0.0
        right_berm = 0.0

        if left_edge_elev is not None and road_surface_elev is not None:
            left_berm = max(0.0, left_edge_elev - road_surface_elev)
        if right_edge_elev is not None and road_surface_elev is not None:
            right_berm = max(0.0, right_edge_elev - road_surface_elev)

        # Compute local gradient along centerline
        gradient = 0.0
        if i > 0 and results:
            prev = results[-1]
            if center_elev is not None and prev.get("center_elev") is not None:
                dz = abs(center_elev - prev["center_elev"])
                ds = interval_m
                gradient = dz / ds if ds > 0 else 0.0

        results.append({
            "station_m": round(station, 1),
            "center_xy": (round(center_pt.x, 3), round(center_pt.y, 3)),
            "center_elev": round(center_elev, 3) if center_elev is not None else None,
            "width_m": round(total_width, 2),
            "left_berm_height_m": round(left_berm, 2),
            "right_berm_height_m": round(right_berm, 2),
            "gradient": round(gradient, 4),
        })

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

def generate_flags(cross_sections, sight_distances, rule_engine, transform, centerline):
    """
    Run all DGMS checks against the measured cross-section data.
    Returns a list of violation flag dicts.
    """
    flags = []
    timestamp = datetime.utcnow().isoformat()

    # Build a lookup for sight distances
    sight_lookup = {sd[0]: sd[1] for sd in sight_distances}

    for cs in cross_sections:
        station = cs["station_m"]
        cx, cy = cs["center_xy"]

        # --- Width check ---
        if cs["width_m"] > 0:
            result = rule_engine.check_width(cs["width_m"])
            if not result["compliant"]:
                flags.append({
                    "violation_type": "haul_road_width",
                    "station_m": station,
                    "measured_value": result["measured"],
                    "unit": "m",
                    "threshold": result["threshold"],
                    "dgms_clause": result["clause"],
                    "status": "FLAGGED",
                    "location": {"x": cx, "y": cy},
                    "timestamp": timestamp,
                })

        # --- Gradient check ---
        if cs["gradient"] > 0:
            result = rule_engine.check_gradient(cs["gradient"])
            if not result["compliant"]:
                flags.append({
                    "violation_type": "gradient",
                    "station_m": station,
                    "measured_value": result["measured"],
                    "unit": "rise/run",
                    "threshold": result["threshold"],
                    "dgms_clause": result["clause"],
                    "status": "FLAGGED",
                    "location": {"x": cx, "y": cy},
                    "timestamp": timestamp,
                })

        # --- Berm checks (both sides) ---
        for side, height in [("left", cs["left_berm_height_m"]),
                             ("right", cs["right_berm_height_m"])]:
            # Only flag if we actually detected an edge (height > 0 means
            # there was an elevation rise; height == 0 could mean no berm at all)
            result = rule_engine.check_berm(height)
            if not result["compliant"]:
                flags.append({
                    "violation_type": f"berm_height_{side}",
                    "station_m": station,
                    "measured_value": result["measured"],
                    "unit": "m",
                    "threshold": result["threshold"],
                    "dgms_clause": result["clause"],
                    "status": "FLAGGED",
                    "location": {"x": cx, "y": cy},
                    "timestamp": timestamp,
                })

        # --- Corner visibility / sight distance ---
        sight_dist = sight_lookup.get(station, float('inf'))
        if sight_dist != float('inf'):
            result = rule_engine.check_corner_visibility(sight_dist)
            if not result["compliant"]:
                flags.append({
                    "violation_type": "corner_visibility",
                    "station_m": station,
                    "measured_value": result["measured"],
                    "unit": "m",
                    "threshold": result["threshold"],
                    "dgms_clause": result["clause"],
                    "status": "FLAGGED",
                    "location": {"x": cx, "y": cy},
                    "timestamp": timestamp,
                })

    return flags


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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 2: DGMS Haul-Road Rule Engine"
    )
    parser.add_argument("--config", default="config.yaml",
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
                        help="Max slope in degrees for road segmentation (default: 8)")
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 2: DGMS Haul-Road Rule Engine")
    print("=" * 60)

    # Validate inputs
    if not os.path.exists(args.dem):
        raise FileNotFoundError(f"DEM not found: {args.dem}")

    engine = DGMSRuleEngine(args.config)

    with rasterio.open(args.dem) as src:
        dem_data = src.read(1)
        transform = src.transform
        crs = src.crs

        print(f"\nDEM: {args.dem}")
        print(f"  Shape: {dem_data.shape}")
        print(f"  CRS: {crs}")
        print(f"  Pixel size: {abs(transform.a):.3f} × {abs(transform.e):.3f} m")

        # --- Step 1: Road segmentation ---
        print("\n[1/5] Segmenting road surface...")
        road_mask = segment_haul_road(
            dem_data, transform,
            slope_threshold_deg=args.slope_threshold
        )
        save_road_mask(road_mask, src, args.road_mask_out)

        # --- Step 2: Centerline extraction ---
        print("\n[2/5] Extracting centerline...")
        centerline = extract_centerline(road_mask, transform)
        if centerline is None:
            print("ERROR: Could not extract centerline. Aborting.")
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
        flags = generate_flags(
            cross_sections, sight_distances, engine, transform, centerline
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

    report = {
        "survey_dem": args.dem,
        "crs": str(crs) if crs else "unknown",
        "centerline_length_m": round(float(centerline.length), 1),
        "num_cross_sections": len(cross_sections),
        "num_violations": len(flags),
        "cross_sections": cross_sections,
        "violations": flags,
    }

    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)

    print(f"\n{'=' * 60}")
    print(f"Analysis complete.")
    print(f"  Cross-sections sampled: {len(cross_sections)}")
    print(f"  Violations found:       {len(flags)}")
    print(f"  Report:                 {args.output}")
    print(f"  Road mask:              {args.road_mask_out}")
    print(f"  Centerline:             {args.centerline_out}")
    print(f"{'=' * 60}")

    # Print violation summary by type
    if flags:
        from collections import Counter
        counts = Counter(f["violation_type"] for f in flags)
        print("\nViolation summary:")
        for vtype, count in counts.most_common():
            print(f"  {vtype}: {count}")


if __name__ == "__main__":
    main()
