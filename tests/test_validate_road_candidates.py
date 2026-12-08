import unittest

from mine_twin.validate_road_candidates import validate
from tests.test_compare_haul_tracks import collection


class RoadCandidateValidationTest(unittest.TestCase):
    area = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[
            [-122.751, 46.729], [-122.748, 46.729], [-122.748, 46.732],
            [-122.751, 46.732], [-122.751, 46.729],
        ]]}}
    ]}
    road = [(-122.75, 46.73), (-122.749, 46.73)]
    other_road = [(-122.75, 46.731), (-122.749, 46.731)]
    outside = [(-122.75, 46.734), (-122.749, 46.734)]

    def test_measures_misses_and_extra_lengths_inside_review_area(self):
        result = validate(collection(self.road, self.road, self.other_road, self.outside),
                          collection(self.road), self.area, "EPSG:6339", 5)
        self.assertEqual(result["length_recall_pct"], 100)
        self.assertAlmostEqual(result["length_precision_pct"], 50, places=1)
        self.assertAlmostEqual(result["predicted_extra_m"], result["reference_m"], places=1)

    def test_no_road_area_reports_extra_length_without_recall(self):
        result = validate(collection(self.road), collection(), self.area, "EPSG:6339", 5)
        self.assertIsNone(result["length_recall_pct"])
        self.assertEqual(result["length_precision_pct"], 0)
        self.assertEqual(result["predicted_extra_m"], result["predicted_m"])

    def test_empty_predictions_count_all_reference_length_as_missed(self):
        result = validate(collection(), collection(self.road), self.area, "EPSG:6339", 5)
        self.assertIsNone(result["length_precision_pct"])
        self.assertEqual(result["length_recall_pct"], 0)
        self.assertEqual(result["reference_missed_m"], result["reference_m"])
