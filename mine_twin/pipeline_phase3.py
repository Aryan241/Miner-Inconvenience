"""
Phase 3: Monsoon/Hydrology Module

Takes a DEM (GeoTIFF) and a road mask (GeoTIFF from Phase 2) to identify
ponding risk zones on haul roads.

Approach:
  1. Fill depressions in the DEM (identifies sinks where water would pool).
  2. Compute D8 flow direction and flow accumulation.
  3. Identify ponding zones = pixels where filled DEM > original DEM.
  4. Intersect ponding zones with the road mask to find road-specific risks.
  5. Rank ponding zones by catchment area (flow accumulation) and depth.

Outputs:
  - ponding_risk_map.tif: raster of ponding depth on roads
  - ponding_report.json: ranked list of ponding zones with locations and depths
"""

import argparse
import os
import json
from collections import deque
import numpy as np
import rasterio
from rasterio.transform import xy
from scipy import ndimage
from skimage.measure import regionprops, label
from datetime import datetime

from mine_twin.provenance import Provenance


# ---------------------------------------------------------------------------
# Depression filling (Priority-Flood algorithm, simplified)
# ---------------------------------------------------------------------------

def fill_depressions(dem_data, nodata=-9999):
    """
    Fill depressions using the Priority-Flood algorithm (Barnes et al. 2014).

    Water is conceptually poured over the surface from the edges inward. A cell
    reached from outside is raised to whichever is higher: its own elevation,
    or the level the water had to reach to get there. Processing cells in
    order of that water level — via a priority queue — guarantees each cell is
    finalised exactly once, so the whole DEM is filled in a single pass of
    O(n log n) rather than by iterating to convergence.

    Replaces two earlier implementations, both of which were wrong:

      * the "fast" morphological variant reduced algebraically to a no-op.
        A 3x3 maximum filter includes its own centre, so local_max >= filled
        everywhere, so min(filled, local_max) == filled; combined with a
        `filled` that started life as a copy of dem_data, every iteration
        returned the input unchanged and the convergence test passed on the
        first pass. It reported zero depressions on every DEM it ever saw.

      * the "exact" variant initialised correctly but relaxed cell-by-cell in
        pure Python over 8 neighbours for up to 1000 sweeps. On a 393x594 grid
        it had not converged after nine minutes, which is why callers reached
        for the no-op instead.

    Edge cells and cells adjacent to nodata are treated as outlets: water
    reaching them leaves the model, so they are seeded at their own elevation.
    """
    import heapq

    filled = dem_data.astype(np.float64, copy=True)
    valid = np.isfinite(filled) & (filled > nodata)

    if not valid.any():
        print("  WARNING: No valid data in DEM.")
        return dem_data.copy()

    rows, cols = filled.shape
    output = np.full((rows, cols), np.inf, dtype=np.float64)
    closed = ~valid              # nodata cells are never processed

    # --- seed the queue with every outlet -----------------------------------
    # An outlet is a valid cell on the raster edge, or one touching nodata:
    # both are places water can escape the model.
    edge = np.zeros((rows, cols), dtype=bool)
    edge[0, :] = edge[-1, :] = True
    edge[:, 0] = edge[:, -1] = True

    # A valid cell with at least one invalid 8-neighbour also drains out.
    touches_nodata = ndimage.binary_dilation(
        ~valid, structure=np.ones((3, 3), dtype=bool)
    ) & valid

    seeds = valid & (edge | touches_nodata)
    if not seeds.any():
        seeds = valid & edge

    heap = []
    for r, c in zip(*np.where(seeds)):
        output[r, c] = filled[r, c]
        heap.append((filled[r, c], int(r), int(c)))
    heapq.heapify(heap)

    # --- flood inward -------------------------------------------------------
    neighbours = ((-1, -1), (-1, 0), (-1, 1),
                  (0, -1),           (0, 1),
                  (1, -1),  (1, 0),  (1, 1))

    while heap:
        level, r, c = heapq.heappop(heap)
        if level > output[r, c]:
            continue                       # stale entry, already improved
        for dr, dc in neighbours:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if closed[nr, nc] or output[nr, nc] != np.inf:
                continue
            # The neighbour cannot sit lower than the water that reached it.
            nlevel = max(filled[nr, nc], level)
            output[nr, nc] = nlevel
            heapq.heappush(heap, (nlevel, nr, nc))

    result = np.where(valid, output, dem_data).astype(dem_data.dtype)
    depth = np.where(valid, result - dem_data, 0.0)
    n_filled = int((depth > 0.01).sum())
    print(f"  Priority-Flood fill complete: {n_filled} cells raised, "
          f"max fill depth {float(depth.max()):.2f} m")
    return result


def fill_depressions_fast(dem_data, nodata=-9999):
    """
    Retained only so existing callers and the --fast flag keep working.

    The former implementation was a no-op (see fill_depressions). Priority-Flood
    is a single O(n log n) pass and needs no approximate counterpart, so this
    now simply delegates rather than trading correctness for a speed that was
    never real.
    """
    return fill_depressions(dem_data, nodata=nodata)


# ---------------------------------------------------------------------------
# Flow direction and accumulation
# ---------------------------------------------------------------------------

def compute_d8_flow_direction(dem_data, transform=None):
    """
    Compute D8 flow direction using vectorized numpy operations.

    Returns an integer array where each cell contains a code (0-7) indicating
    the steepest downhill neighbor direction.

    Direction encoding:
        5 6 7
        4 . 0
        3 2 1
    """
    print("  Computing D8 flow direction (vectorized)...")

    offsets = [(0, 1), (1, 1), (1, 0), (1, -1),
               (0, -1), (-1, -1), (-1, 0), (-1, 1)]
    distances = [1.0, np.sqrt(2), 1.0, np.sqrt(2),
                 1.0, np.sqrt(2), 1.0, np.sqrt(2)]
    if transform is not None:
        distances = [
            np.hypot(transform.a * dc + transform.b * dr,
                     transform.d * dc + transform.e * dr)
            for dr, dc in offsets
        ]

    rows, cols = dem_data.shape
    flow_dir = np.full((rows, cols), -1, dtype=np.int8)
    max_slope = np.zeros((rows, cols), dtype=np.float32)

    # Pad dem_data with NaN to handle edges safely without loops
    padded_dem = np.pad(dem_data, pad_width=1, mode='constant', constant_values=np.nan)
    
    # Extract the central view (matches dem_data shape)
    center = padded_dem[1:-1, 1:-1]
    
    for d, (dr, dc) in enumerate(offsets):
        # Extract the shifted view for this neighbor
        # If dr=0, dc=1, we want the view shifted right, which corresponds to padded_dem[1:-1, 2:]
        r_start = 1 + dr
        r_end = r_start + rows
        c_start = 1 + dc
        c_end = c_start + cols
        
        neighbor = padded_dem[r_start:r_end, c_start:c_end]
        
        # Calculate slope: (center - neighbor) / distance
        # Positive slope means downhill
        slope = (center - neighbor) / distances[d]
        
        # Update flow_dir where this neighbor provides a steeper downhill slope
        update_mask = np.isfinite(slope) & (slope > max_slope)
        max_slope[update_mask] = slope[update_mask]
        flow_dir[update_mask] = d

    # Propagate routes back across equal-height cells from downhill links
    # and open boundaries. Each new link points to an already reached cell.
    valid = np.isfinite(dem_data)
    interior = ndimage.binary_erosion(
        valid, structure=np.ones((3, 3), dtype=bool), border_value=0
    )
    reached = valid & ((flow_dir >= 0) | ~interior)
    queue = deque(zip(*np.nonzero(reached)))
    while queue:
        r, c = queue.popleft()
        for direction, (dr, dc) in enumerate(offsets):
            nr, nc = r + dr, c + dc
            if (0 <= nr < rows and 0 <= nc < cols and not reached[nr, nc]
                    and valid[nr, nc] and dem_data[nr, nc] == dem_data[r, c]):
                flow_dir[nr, nc] = (direction + 4) % 8
                reached[nr, nc] = True
                queue.append((nr, nc))

    return flow_dir


def compute_flow_accumulation(flow_dir):
    """
    Compute flow accumulation from D8 flow direction using topological sort.

    Each cell accumulates the count of all upstream cells that flow into it.
    """
    print("  Computing flow accumulation...")

    offsets = [(0, 1), (1, 1), (1, 0), (1, -1),
               (0, -1), (-1, -1), (-1, 0), (-1, 1)]

    rows, cols = flow_dir.shape
    accum = np.ones((rows, cols), dtype=np.float64)

    # Count incoming flows for each cell
    in_degree = np.zeros((rows, cols), dtype=np.int32)
    for r in range(rows):
        for c in range(cols):
            d = flow_dir[r, c]
            if d >= 0:
                dr, dc = offsets[d]
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    in_degree[nr, nc] += 1

    # Topological sort (BFS from cells with no incoming flow)
    from collections import deque
    queue = deque()
    for r in range(rows):
        for c in range(cols):
            if in_degree[r, c] == 0 and flow_dir[r, c] >= 0:
                queue.append((r, c))

    while queue:
        r, c = queue.popleft()
        d = flow_dir[r, c]
        if d >= 0:
            dr, dc = offsets[d]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                accum[nr, nc] += accum[r, c]
                in_degree[nr, nc] -= 1
                if in_degree[nr, nc] == 0:
                    queue.append((nr, nc))

    return accum


# ---------------------------------------------------------------------------
# Ponding zone identification
# ---------------------------------------------------------------------------

def identify_ponding_zones(original_dem, filled_dem, flow_accum,
                           road_mask, transform, min_depth_m=0.05):
    """
    Identify ponding zones where filled_dem > original_dem (i.e., depressions
    that were filled), intersected with the road mask.

    Returns:
      List of ponding zone dicts with location, area, depth, and catchment info.
    """
    print("  Identifying terrain depressions in the screening area...")

    depth_map = filled_dem - original_dem
    # Only care about depressions on the road
    road_ponding = (depth_map > min_depth_m) & road_mask

    if not road_ponding.any():
        print("  No depressions met the screening threshold.")
        return [], depth_map * road_mask

    # Label connected ponding zones
    labeled = label(road_ponding)
    zones = []

    px_area = abs(transform.a * transform.e)

    for region in regionprops(labeled):
        zone_mask = (labeled == region.label)
        zone_depths = depth_map[zone_mask]
        zone_accum = flow_accum[zone_mask]

        # Center of mass in pixel coords → map coords
        cr, cc = region.centroid
        map_x, map_y = xy(transform, int(cr), int(cc))

        zones.append({
            "zone_id": region.label,
            "area_m2": round(region.area * px_area, 1),
            "max_depth_m": round(float(zone_depths.max()), 3),
            "mean_depth_m": round(float(zone_depths.mean()), 3),
            "volume_m3": round(float(zone_depths.sum()) * px_area, 3),
            "max_catchment_accumulation": int(zone_accum.max()),
            "location": {"x": round(map_x, 3), "y": round(map_y, 3)},
            "risk_rank": None,  # Filled below
        })

    # Rank by a composite score: volume × catchment accumulation
    for z in zones:
        z["_score"] = z["volume_m3"] * np.log1p(z["max_catchment_accumulation"])
    zones.sort(key=lambda z: z["_score"], reverse=True)
    for rank, z in enumerate(zones, 1):
        z["risk_rank"] = rank
        del z["_score"]

    print(f"  Found {len(zones)} terrain depression(s) in the screening area.")
    return zones, depth_map * road_mask


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: Monsoon/Hydrology Module"
    )
    parser.add_argument("--dem", required=True,
                        help="Path to input DEM GeoTIFF")
    parser.add_argument("--road_mask", default=None,
                        help="Path to road mask GeoTIFF from Phase 2 (if omitted, analyzes entire DEM)")
    parser.add_argument("--output_raster", default="ponding_risk_map.tif",
                        help="Output ponding depth raster")
    parser.add_argument("--output_report", default="ponding_report.json",
                        help="Output ponding report JSON")
    parser.add_argument("--fast", action="store_true",
                        help="Legacy option. Both modes use exact Priority-Flood.")
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 3: Monsoon/Hydrology Module")
    print("=" * 60)

    if not os.path.exists(args.dem):
        raise FileNotFoundError(f"DEM not found: {args.dem}")

    with rasterio.open(args.dem) as src:
        dem_data = src.read(1, masked=True).astype(np.float64).filled(np.nan)
        transform = src.transform
        meta = src.meta.copy()
        if src.crs and (not src.crs.is_projected or src.crs.linear_units_factor[1] != 1.0):
            parser.error("Drainage screening requires a projected CRS in metres.")

        print(f"\nDEM: {args.dem}")
        print(f"  Shape: {dem_data.shape}")

        # Load road mask
        if args.road_mask:
            if not os.path.isfile(args.road_mask):
                parser.error(f"Road mask not found: {args.road_mask}")
            with rasterio.open(args.road_mask) as mask_src:
                if (mask_src.shape != src.shape or mask_src.transform != transform
                        or mask_src.crs != src.crs):
                    parser.error("Road mask must match the DEM grid and coordinate reference.")
                road_mask = mask_src.read(1, masked=True).filled(0) > 0
            print(f"  Road mask: {args.road_mask} ({road_mask.sum()} road pixels)")
        else:
            print("  WARNING: No road mask provided. Analyzing entire DEM.")
            road_mask = np.ones(dem_data.shape, dtype=bool)

        # 1. Depression filling
        print("\n[1/4] Filling depressions...")
        filled_dem = fill_depressions(dem_data)

        # 2. Flow direction
        print("\n[2/4] Computing flow direction...")
        flow_dir = compute_d8_flow_direction(filled_dem, transform)

        # 3. Flow accumulation
        print("\n[3/4] Computing flow accumulation...")
        flow_accum = compute_flow_accumulation(flow_dir)

        # 4. Ponding zones
        print("\n[4/4] Identifying ponding zones...")
        zones, ponding_depth = identify_ponding_zones(
            dem_data, filled_dem, flow_accum, road_mask, transform
        )

    # Save ponding depth raster
    meta.update(dtype='float32', count=1, nodata=np.nan)
    with rasterio.open(args.output_raster, 'w', **meta) as dst:
        dst.write(ponding_depth.astype(np.float32), 1)
    print(f"\nPonding depth raster saved to {args.output_raster}")

    # Save report
    # Ponding depth and volume are absolute lengths, so an unsurveyed model
    # scale makes them uncertifiable no matter how correct the hydrology is.
    prov = Provenance(dem_path=args.dem)
    for z in zones:
        prov.annotate(z, "ponding_depth", compliant=False)
        z["status"] = "INDETERMINATE"
        z.pop("provisional_verdict", None)
        z.setdefault("blocked_by", []).append("terrain_screening_only")

    report = {
        "dem": args.dem,
        "analysis_type": "terrain_depression_screening",
        "screening_extent": "road_mask" if args.road_mask else "whole_dem",
        "road_mask": args.road_mask,
        "fill_method": "priority_flood",
        "depth_raster": os.path.relpath(
            args.output_raster, start=os.path.dirname(os.path.abspath(args.output_report))
        ),
        "timestamp": datetime.utcnow().isoformat(),
        "provenance": prov.as_dict(),
        "num_ponding_zones": len(zones),
        "ponding_zones": zones,
    }
    with open(args.output_report, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Ponding report saved to {args.output_report}")

    # Print summary
    print("Terrain screening only. Depth is measured relative to the estimated spill level.")
    if zones:
        print("\nHighest-ranked terrain depressions:")
        for z in zones[:5]:
            print(f"  Rank {z['risk_rank']}: depth={z['max_depth_m']:.2f}m, "
                  f"area={z['area_m2']:.0f}m², volume={z['volume_m3']:.2f}m³")


if __name__ == "__main__":
    main()
