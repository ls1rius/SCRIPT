import unittest

import numpy as np

from script.audit_codec_hit import label, transitions


class TestHit(unittest.TestCase):
    def test_codes(self):
        self.assertEqual(label(None, [1], [1]), -1)
        for high in [0, 1]:
            for low in [0, 1]:
                self.assertEqual(label([1, 2], [2 - high], [2 - low]), 2 * high + low)
        with self.assertRaises(AssertionError):
            label([1, 1], [1], [])

    def test_orientation(self):
        x = np.array([[[1, 0, 0, 0]], [[0, 0, 0, 1]]])
        z = transitions(x, np.array([2, 1]))
        self.assertEqual(z["mean"].tolist(), [[1], [1]])
        self.assertEqual(z["interaction"].tolist(), [[2], [-2]])
        self.assertEqual(z["h"].tolist(), [[2], [0]])
        self.assertEqual(z["l"].tolist(), [[0], [2]])
        with self.assertRaises(AssertionError):
            transitions(x, np.array([0, 2]))
