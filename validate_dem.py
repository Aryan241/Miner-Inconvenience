"""
Validation Script: DGMS Metrology Accuracy

Compares measured coordinates, distances, and elevations from the generated
DEM/orthomosaic against manual ground-truth checkpoints (e.g., from RTK GPS or
total station surveys).

Input:
  - dem.tif: The generated DEM
  - checkpoints.csv: Ground truth points
    Format: id,x_true,y_true,z_true
"""

import argparse
import os
import pandas as pd
import numpy as np
import rasterio
from rasterio.transform import rowcol

def main():
    parser = argparse.ArgumentParser(description="Validate DEM against ground truth checkpoints")
    parser.add_argument("--dem", required=True, help="Path to generated DEM")
    parser.add_argument("--checkpoints", required=True, help="Path to checkpoints CSV")
    args = parser.parse_args()

    if not os.path.exists(args.dem):
        print(f"Error: DEM not found at {args.dem}")
        return
    
    if not os.path.exists(args.checkpoints):
        print(f"Error: Checkpoints file not found at {args.checkpoints}")
        return

    # Load checkpoints
    try:
        df = pd.read_csv(args.checkpoints)
        required_cols = {'id', 'x_true', 'y_true', 'z_true'}
        if not required_cols.issubset(df.columns):
            print(f"Error: CSV must contain columns: {required_cols}")
            return
    except Exception as e:
        print(f"Error loading checkpoints: {e}")
        return

    print("=" * 60)
    print("DEM Metrology Validation")
    print("=" * 60)
    
    errors_z = []

    with rasterio.open(args.dem) as src:
        dem_data = src.read(1)
        transform = src.transform
        
        print(f"DEM: {args.dem}")
        print(f"  Shape: {dem_data.shape}")
        print(f"  CRS: {src.crs}\n")
        
        print(f"{'ID':<10} | {'True Z':<10} | {'Measured Z':<12} | {'Error (m)':<10}")
        print("-" * 50)

        for _, row in df.iterrows():
            pt_id = row['id']
            x_true, y_true, z_true = row['x_true'], row['y_true'], row['z_true']
            
            try:
                r, c = rowcol(transform, x_true, y_true)
            except Exception:
                print(f"{pt_id:<10} | {z_true:<10.3f} | {'OUT OF BOUNDS':<12} | -")
                continue
            
            if 0 <= r < dem_data.shape[0] and 0 <= c < dem_data.shape[1]:
                z_meas = dem_data[r, c]
                if np.isfinite(z_meas) and z_meas > (src.nodata or -9000):
                    err = z_meas - z_true
                    errors_z.append(err)
                    print(f"{pt_id:<10} | {z_true:<10.3f} | {z_meas:<12.3f} | {err:<10.3f}")
                else:
                    print(f"{pt_id:<10} | {z_true:<10.3f} | {'NODATA':<12} | -")
            else:
                print(f"{pt_id:<10} | {z_true:<10.3f} | {'OUT OF BOUNDS':<12} | -")

    if errors_z:
        errors_z = np.array(errors_z)
        rmse = np.sqrt(np.mean(errors_z**2))
        mae = np.mean(np.abs(errors_z))
        mean_err = np.mean(errors_z)
        
        print("\n" + "=" * 60)
        print("Validation Statistics:")
        print(f"  Valid Checkpoints: {len(errors_z)}")
        print(f"  RMSE (Z):          {rmse:.3f} m")
        print(f"  Mean Abs Err (Z):  {mae:.3f} m")
        print(f"  Mean Error (Z):    {mean_err:.3f} m (bias)")
        print("=" * 60)
        
        # DGMS typically requires high accuracy for volumetric measurements.
        if rmse > 0.20:
            print("\nWARNING: RMSE > 20cm. The photogrammetry model might not be accurately")
            print("georeferenced or requires better GCP distribution.")
        else:
            print("\nSUCCESS: Metrology accuracy is within expected tolerances.")
    else:
        print("\nNo valid checkpoints found within the DEM bounds.")

if __name__ == "__main__":
    main()
