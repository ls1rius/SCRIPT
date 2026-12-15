import unittest

from script.audit_recent_joint import holm, mixture


class JointTest(unittest.TestCase):
    def test_paired_video_sampling(self):
        result = mixture({"small": [1, 1, 0, -1], "big": [4, 2, 0, -2]})
        self.assertAlmostEqual(result["empirical_break_even_30_share"], 0.5)
        self.assertEqual(result["mixtures"]["50"]["ci_pp"], [0, 0])
        self.assertEqual(result["mixtures"]["100"]["pp"], 60)
        self.assertEqual(result["mixtures"]["0"]["pp"], -60)
        self.assertIsNone(
            mixture({"a": [10, 2, -1, 1]})["empirical_break_even_30_share"]
        )

    def test_correction(self):
        self.assertEqual(
            holm({"a": 0.1, "b": 0.11, "c": 0.9}),
            {"a": 0.1 * 3, "b": 0.1 * 3, "c": 0.9},
        )
        self.assertEqual(holm({"a": 0.75, "b": 0.9}), {"a": 1, "b": 1})
        with self.assertRaises(ValueError):
            holm({"x": -0.1})
