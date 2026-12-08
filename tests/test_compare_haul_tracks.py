import unittest

from mine_twin.compare_haul_tracks import compare


def collection(*lines):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": coords},
         "properties": {"status": "candidate_for_review"}}
        for coords in lines
    ]}


class HaulTrackComparisonTest(unittest.TestCase):
    def test_match_and_unmatched_keep_candidate_status(self):
        near = [(-122.75, 46.73), (-122.749, 46.73)]
        far = [(-122.75, 46.74), (-122.749, 46.74)]
        candidates = collection(near, far)
        result = compare(candidates, collection(near, near), "EPSG:6339", 5)
        properties = [feature["properties"] for feature in result["features"]]
        self.assertEqual([p["track_overlap_pct"] for p in properties], [100, 0])
        self.assertTrue(all(p["status"] == "candidate_for_review" for p in properties))
        self.assertNotIn("track_overlap_pct", candidates["features"][0]["properties"])

    def test_empty_tracks_do_not_supply_evidence(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            compare(collection(), collection(), "EPSG:6339", 5)
