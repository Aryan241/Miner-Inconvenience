import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin

from mine_twin.pipeline_phase3 import compute_d8_flow_direction, compute_flow_accumulation, main


class DrainageExportTest(unittest.TestCase):
    def test_flat_drains_through_single_downhill_outlet(self):
        dem = np.full((7, 7), 10.0)
        dem[2:5, 2:5] = 5
        dem[3, :2] = [0, 4]
        directions = compute_d8_flow_direction(dem)
        self.assertTrue(np.all(directions[2:5, 2:5] >= 0))
        self.assertGreaterEqual(compute_flow_accumulation(directions)[3, 0], 11)

    def test_grid_alignment_and_screening_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            grid = from_origin(500000, 2000000, 1, 1)
            profile = dict(driver="GTiff", width=7, height=7, count=1,
                           dtype="float32", crs="EPSG:32643", nodata=np.nan)
            dem = np.zeros((7, 7), dtype="float32")
            dem[3, 3] = -2
            dem[0, 0] = np.nan
            with rasterio.open(root / "dem.tif", "w", transform=grid, **profile) as dst:
                dst.write(dem, 1)
            mask = root / "mask.tif"
            args = ["phase3", "--dem", str(root / "dem.tif"), "--road_mask", str(mask),
                    "--output_raster", str(root / "depth.tif"),
                    "--output_report", str(root / "report.json")]
            with rasterio.open(mask, "w", transform=from_origin(500001, 2000000, 1, 1),
                               **profile) as dst:
                dst.write(np.ones_like(dem), 1)
            with patch("sys.argv", args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main()
            self.assertEqual(error.exception.code, 2)
            self.assertFalse((root / "report.json").exists())

            with rasterio.open(mask, "w", transform=grid, **profile) as dst:
                dst.write(np.ones_like(dem), 1)
            with patch("sys.argv", args):
                main()
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["screening_extent"], "road_mask")
            self.assertEqual(report["num_ponding_zones"], 1)
            zone = report["ponding_zones"][0]
            self.assertEqual(zone["max_depth_m"], 2)
            self.assertEqual(zone["status"], "INDETERMINATE")
            self.assertEqual(report["depth_raster"], "depth.tif")
            with rasterio.open(root / report["depth_raster"]) as src:
                depth = src.read(1, masked=True)
            self.assertTrue(depth.mask[0, 0])
            self.assertFalse(depth.mask[0, 1])
            self.assertEqual(depth[0, 1], 0)
            self.assertEqual(depth[3, 3], 2)
