import unittest

import numpy as np

from script_core.prefix_trajectory import aggregate, trace


class TestTrajectory(unittest.TestCase):
    def test_disappears_twice(self):
        stamps = np.tile(1000 * np.arange(192), (4, 1))
        stamps[-1, 0] = 500
        scores = np.zeros((4, 192))
        scores[1, 0] = -1
        r = trace([192, 194, 197, 199], stamps, scores, (0, 0.5), 199)
        self.assertEqual(r["16"]["flips"], [2, 5, 7])
        self.assertEqual(r["16"]["steps"], 4)
        self.assertEqual(r["stored_steps"], 7)
        self.assertEqual(r["16"]["first_loss"], "displaced")
        self.assertEqual(aggregate([r], 16)["reentered"], 1)

    def test_storage(self):
        stamps = np.tile(1000 * np.arange(192), (2, 1))
        stamps[-1, 0] = 500
        scores = np.zeros((2, 192))
        r = trace([192, 193], stamps, scores, (0, 0.5), 193)
        self.assertEqual(r["16"]["first_loss"], "storage_lost")
        with self.assertRaises(ValueError):
            trace([192, 193], stamps[::-1], scores, (0, 0.5), 193)

    def test_transient(self):
        stamps = np.tile(1000 * np.arange(192), (3, 1))
        scores = np.zeros((3, 192))
        scores[1, 50] = 1
        r = trace([192, 195, 202], stamps, scores, (50, 51), 202)
        s = aggregate([r], 16)
        self.assertEqual((s["steps"], s["hidden"], s["transient_only"]), (7, 1, 1))
        self.assertEqual(aggregate([r], 64)["always"], 1)
