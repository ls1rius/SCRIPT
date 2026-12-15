import unittest

from script_core.reference_mask import PAIRS, select


class MaskTest(unittest.TestCase):
    def test_common_mask_edges_and_ties(self):
        times = list(range(0, 1920, 10))
        for i in range(192):
            t = times[i]
            chosen, masks = select(times, [t, t + 10], [0] * 192, list(range(192)))
            self.assertEqual([i], masks["exact"])
            self.assertEqual(len(masks["gap"]), len(masks["far"]))
            self.assertFalse(set(masks["gap"]) & set(masks["far"]))
            for k, (a, b) in PAIRS.items():
                kept = [s for j, s in enumerate(times) if j not in masks[k]]
                self.assertEqual(chosen[a], kept[:16])
                self.assertEqual(chosen[b], kept[-16:])

    def test_unobserved_event(self):
        chosen, masks = select(list(range(0, 1920, 10)), [1, 10], [0] * 192, [0] * 192)
        self.assertFalse(masks["exact"])
        self.assertEqual(chosen["high16"], chosen["exact"])
        self.assertEqual(chosen["gap"][0], 130)

    def test_invalid(self):
        for b in [[0, 61], [1, 1], [500, 501], [70, 80]]:
            with self.assertRaises(ValueError):
                select(list(range(192)), b, [1] * 192, [0] * 192)
