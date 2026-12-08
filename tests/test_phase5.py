import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from mine_twin.pipeline_phase5 import (
    analyze_slope_angles,
    analyze_slope_angles_from_dem,
    compute_volumetric_change,
)


class Phase5Tests(unittest.TestCase):
    def test_dem_slope_screening_accepts_nan_nodata(self):
        rules = {"slope_angles": {"bench_face_max_deg": 60, "dump_slope_max_deg": 28}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slope.tif"
            elevations = np.tile(np.arange(9, dtype=np.float32), (9, 1))
            elevations[:, 0] = np.nan
            with rasterio.open(path, "w", driver="GTiff", width=9, height=9, count=1,
                               dtype="float32", crs="EPSG:32643", nodata=np.nan,
                               transform=from_origin(500000, 2000000, 1, 1)) as dst:
                dst.write(elevations, 1)
            faces, _ = analyze_slope_angles_from_dem(path, rules)
        face, = faces
        self.assertEqual(face["mean_angle_deg"], 45)
        self.assertEqual(face["area_m2"], 42)

    def test_threshold_filters_change_without_reducing_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            grid = from_origin(500000, 2000000, 1, 1)
            earlier, later = root / "earlier.tif", root / "later.tif"
            self.write_dem(earlier, [[10, 10, 10, 10, 10]], grid)
            self.write_dem(later, [[10.125, 9.75, 10.5, 9.875, 10]], grid)
            stable_mask = root / "stable.tif"
            self.write_dem(stable_mask, [[1, 0, 0, 1, 0]], grid)
            report = compute_volumetric_change(
                earlier, later, min_change_m=0.25, stable_mask=stable_mask
            )
            self.assertEqual(report["min_change_m"], 0.25)
            self.assertEqual(report["coverage_fraction"], 1.0)
            self.assertEqual(report["below_threshold_area_m2"], 2)
            self.assertEqual(report["below_threshold_cut_m3"], 0.125)
            self.assertEqual(report["below_threshold_fill_m3"], 0.125)
            self.assertEqual(report["stable_ground"]["bias_m"], 0)
            self.assertEqual(report["stable_ground"]["rmse_m"], 0.125)
            with rasterio.open(report["change_map"]) as raster:
                np.testing.assert_array_equal(raster.read(1), [[0, -0.25, 0.5, 0, 0]])

    def test_face_inclination_from_plane_normal(self):
        rules = {"slope_angles": {
            "bench_face_max_deg": 70, "dump_slope_max_deg": 28,
            "overall_bench_angle_cap_deg": 45,
        }}
        for angle in (0, 60, 90):
            with self.subTest(angle=angle):
                radians = np.deg2rad(angle)
                normal = [np.sin(radians), 0, np.cos(radians)]
                with patch("mine_twin.pipeline_phase5.load_point_cloud", return_value=np.zeros((20, 3))), \
                     patch("mine_twin.pipeline_phase5.fit_plane_ransac", return_value=(normal, 1.0)):
                    faces, _ = analyze_slope_angles("fixture.ply", rules, min_slope_deg=0)
                self.assertEqual(faces[0]["face_angle_deg"], angle)

    def test_volume_and_mask_on_matching_grids(self):
        with tempfile.TemporaryDirectory() as directory:
            earlier = Path(directory) / "earlier.tif"
            later = Path(directory) / "later.tif"
            grid = from_origin(500000, 2000000, 2, 2)
            self.write_dem(earlier, [[10, 10], [10, -9999]], grid)
            self.write_dem(later, [[12, 9], [10, 100]], grid)
            report = compute_volumetric_change(str(earlier), str(later))
            self.assertEqual(report["fill_volume_m3"], 8)
            self.assertEqual(report["cut_volume_m3"], 4)
            self.assertEqual(report["net_volume_m3"], 4)
            self.assertEqual(report["valid_area_m2"], 12)
            with rasterio.open(report["change_map"]) as raster:
                change = raster.read(1, masked=True)
            self.assertEqual(change[1, 0], 0)
            self.assertFalse(change.mask[1, 0])
            self.assertTrue(change.mask[1, 1])
            mask = Path(directory) / "area.tif"
            restricted = Path(directory) / "restricted.tif"
            self.write_dem(mask, [[0, 1], [0, 1]], grid)
            report = compute_volumetric_change(earlier, later, mask, output_path=restricted)
            self.assertEqual(report["cut_volume_m3"], 4)
            self.assertEqual(report["fill_volume_m3"], 0)
            self.assertEqual(report["requested_area_m2"], 8)
            self.assertEqual(report["coverage_fraction"], 0.5)
            with rasterio.open(restricted) as raster:
                self.assertEqual(raster.read(1, masked=True).count(), 1)

    def test_equal_shape_shifted_grid_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            earlier = Path(directory) / "earlier.tif"
            later = Path(directory) / "later.tif"
            self.write_dem(earlier, [[10]], from_origin(500000, 2000000, 2, 2))
            self.write_dem(later, [[10]], from_origin(500001, 2000000, 2, 2))
            with self.assertRaisesRegex(ValueError, "DEM grids differ"):
                compute_volumetric_change(str(earlier), str(later))

    @staticmethod
    def write_dem(path, elevations, transform):
        values = np.array(elevations, dtype="float32")
        height, width = values.shape
        with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                           count=1, dtype=values.dtype, crs="EPSG:32643",
                           transform=transform, nodata=-9999) as raster:
            raster.write(values, 1)


if __name__ == "__main__":
    unittest.main()
