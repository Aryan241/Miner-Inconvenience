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
import numpy as np
import rasterio
from rasterio.transform import xy
from scipy import ndimage
from skimage.measure import regionprops, label
from datetime import datetime


# ---------------------------------------------------------------------------
# Depression filling (Priority-Flood algorithm, simplified)
# ---------------------------------------------------------------------------

def fill_depressions(dem_data, nodata=-9999):
    """
    Fill depressions in a DEM using an iterative approach.

    This is a simplified implementation of the Wang & Liu (2006) algorithm.
    For production use, replace with WhiteboxTools or RichDEM:
        import whitebox
        wbt = whitebox.WhiteboxTools()
        wbt.fill_depressions("dem.tif", "filled.tif")

    The approach here:
      1. Initialize filled DEM to a very high value everywhere except the boundary.
      2. Iteratively lower interior cells to match neighbors, ensuring no sinks.
    """
    print("  Running depression filling...")

    filled = dem_data.copy()
    mask = np.isfinite(filled) & (filled > nodata)

    if not mask.any():
        print("  WARNING: No valid data in DEM.")
        return filled

    # Set interior cells to a high value
    high_val = np.nanmax(dem_data[mask]) + 100.0
    interior = np.ones_like(dem_data, dtype=bool)
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False
    interior &= mask

    filled[interior] = high_val

    # Boundary cells keep their original value
    boundary = mask & ~interior
    filled[boundary] = dem_data[boundary]

    # Iterative lowering
    # D8 neighbor offsets
    offsets = [(-1, -1), (-1, 0), (-1, 1),
               (0, -1),          (0, 1),
               (1, -1),  (1, 0),  (1, 1)]

    max_iterations = 1000
    for iteration in range(max_iterations):
        changed = False
        rows, cols = np.where(interior)

        for r, c in zip(rows, cols):
            if not mask[r, c]:
                continue

            # Find minimum neighbor
            min_neighbor = high_val
            for dr, dc in offsets:
                nr, nc = r + dr, c + dc
                if 0 <= nr < dem_data.shape[0] and 0 <= nc < dem_data.shape[1]:
                    if mask[nr, nc]:
                        min_neighbor = min(min_neighbor, filled[nr, nc])

            # Lower this cell if possible
            new_val = max(dem_data[r, c], min_neighbor)
            if new_val < filled[r, c]:
                filled[r, c] = new_val
                changed = True

        if not changed:
            print(f"  Depression filling converged after {iteration + 1} iterations.")
            break
    else:
        print(f"  WARNING: Depression filling did not fully converge after {max_iterations} iterations.")
        print("  For large DEMs, use WhiteboxTools: wbt.fill_depressions()")

    return filled


def fill_depressions_fast(dem_data, nodata=-9999):
    """
    Fast approximate depression filling using iterative morphological max filtering.
    Much faster than the pixel-by-pixel approach for large DEMs.
    """
    print("  Running fast depression filling (morphological approach)...")

    mask = np.isfinite(dem_data) & (dem_data > nodata)
    filled = dem_data.copy()

    # Iteratively raise depressions by local maximum filtering
    for i in range(50):
        # 3x3 maximum filter — raises sinks to the level of their lowest neighbor
        local_max = ndimage.maximum_filter(filled, size=3)
        # Only raise cells, never lower them; and only where original data exists
        new_filled = np.where(mask, np.maximum(dem_data, np.minimum(filled, local_max)), filled)

        if np.allclose(new_filled[mask], filled[mask], atol=1e-6):
            print(f"  Fast fill converged after {i + 1} iterations.")
            break
        filled = new_filled

    return filled


# ---------------------------------------------------------------------------
# Flow direction and accumulation
# ---------------------------------------------------------------------------

def compute_d8_flow_direction(dem_data):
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
    print("  Identifying ponding zones on road surface...")

    depth_map = filled_dem - original_dem
    # Only care about depressions on the road
    road_ponding = (depth_map > min_depth_m) & road_mask

    if not road_ponding.any():
        print("  No significant ponding zones found on road surface.")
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

    print(f"  Found {len(zones)} ponding zone(s) on road surface.")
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
                        help="Use fast (approximate) depression filling instead of exact")
    args = parser.parse_args()

    print("=" * 60)
    print("Phase 3: Monsoon/Hydrology Module")
    print("=" * 60)

    if not os.path.exists(args.dem):
        raise FileNotFoundError(f"DEM not found: {args.dem}")

    with rasterio.open(args.dem) as src:
        dem_data = src.read(1).astype(np.float64)
        transform = src.transform
        meta = src.meta.copy()

        print(f"\nDEM: {args.dem}")
        print(f"  Shape: {dem_data.shape}")

        # Load road mask
        if args.road_mask and os.path.exists(args.road_mask):
            with rasterio.open(args.road_mask) as mask_src:
                road_mask = mask_src.read(1).astype(bool)
            print(f"  Road mask: {args.road_mask} ({road_mask.sum()} road pixels)")
        else:
            print("  WARNING: No road mask provided. Analyzing entire DEM.")
            road_mask = np.ones(dem_data.shape, dtype=bool)

        # 1. Depression filling
        print("\n[1/4] Filling depressions...")
        if args.fast:
            filled_dem = fill_depressions_fast(dem_data)
        else:
            # For DEMs larger than 500x500, auto-switch to fast mode
            if dem_data.shape[0] * dem_data.shape[1] > 250000:
                print("  Large DEM detected — switching to fast fill mode.")
                filled_dem = fill_depressions_fast(dem_data)
            else:
                filled_dem = fill_depressions(dem_data)

        # 2. Flow direction
        print("\n[2/4] Computing flow direction...")
        flow_dir = compute_d8_flow_direction(filled_dem)

        # 3. Flow accumulation
        print("\n[3/4] Computing flow accumulation...")
        flow_accum = compute_flow_accumulation(flow_dir)

        # 4. Ponding zones
        print("\n[4/4] Identifying ponding zones...")
        zones, ponding_depth = identify_ponding_zones(
            dem_data, filled_dem, flow_accum, road_mask, transform
        )

    # Save ponding depth raster
    meta.update(dtype='float32', count=1, nodata=0.0)
    with rasterio.open(args.output_raster, 'w', **meta) as dst:
        dst.write(ponding_depth.astype(np.float32), 1)
    print(f"\nPonding depth raster saved to {args.output_raster}")

    # Save report
    report = {
        "dem": args.dem,
        "timestamp": datetime.utcnow().isoformat(),
        "num_ponding_zones": len(zones),
        "ponding_zones": zones,
    }
    with open(args.output_report, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Ponding report saved to {args.output_report}")

    # Print summary
    if zones:
        print(f"\nTop ponding risks:")
        for z in zones[:5]:
            print(f"  Rank {z['risk_rank']}: depth={z['max_depth_m']:.2f}m, "
                  f"area={z['area_m2']:.0f}m², volume={z['volume_m3']:.2f}m³")


if __name__ == "__main__":
    main()
