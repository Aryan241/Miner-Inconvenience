import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rasterio.transform import from_origin
from shapely.geometry import LineString

from mine_twin.pipeline_phase2 import save_candidate_routes


class CandidateExportTest(unittest.TestCase):
    def test_contrast_does_not_replace_or_renumber_base_candidates(self):
        short = LineString([(500000, 5100000), (500050, 5100000)])
        overlapping = LineString([(500000, 5100000), (500100, 5100000)])
        redundant = LineString([(500000, 5100001), (500060, 5100001)])
        distant = LineString([(500000, 5100010), (500040, 5100010)])
        grid = from_origin(500000, 5100010, 1, 1)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "routes.geojson"
            with patch("mine_twin.pipeline_phase2.extract_candidate_centerlines",
                       side_effect=[[short], [short], [overlapping, redundant, distant]]):
                save_candidate_routes({"mean_score": None}, grid, "EPSG:6339", path, 25, 2)
                original, = json.loads(path.read_text())["features"]
                save_candidate_routes({"mean_score": None, "dark_contrast": None},
                                      grid, "EPSG:6339", path, 25, 2)
                base, extension, other = json.loads(path.read_text())["features"]

        self.assertEqual(base, original)
        self.assertEqual(extension["properties"]["method"], "dark_contrast")
        self.assertEqual(extension["properties"]["length_m"], 100)
        self.assertEqual(other["properties"]["length_m"], 40)
