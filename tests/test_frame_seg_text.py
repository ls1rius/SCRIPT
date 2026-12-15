import unittest

import numpy as np

from script_core import frame_seg_text as ft
from tests.test_frame_seg import blocks


class FrameSegTextTest(unittest.TestCase):
    def test_bounds_come_from_text_medoids_from_image(self):
        image = blocks([180])                       # one visual scene
        text = blocks([60, 30, 90], seed=1)         # three caption scenes
        chosen, info = ft.select(image, text)
        self.assertEqual(info['k'], 3)
        self.assertEqual(info['bounds_k'], [(0, 60), (60, 90), (90, 180)])
        self.assertEqual(len(chosen['segK_short']), 3)
        for t, (a, b) in zip(chosen['segK_short'], info['bounds_k']):
            self.assertTrue(a < t < b - 1)
        self.assertEqual(len(chosen['segK_cover']), 16)
        self.assertTrue(set(chosen['segK_short']) <= set(chosen['segK_cover']))

    def test_counts_many_segments(self):
        text = blocks([6] * 30, dim=40, seed=2)
        chosen, info = ft.select(blocks([180]), text)
        k = info['k']
        self.assertGreater(k, 16)
        self.assertEqual(chosen['segK_short'], chosen['seg16_medoid'])
        self.assertEqual(chosen['segK_cover'], chosen['seg16_medoid'])
        self.assertEqual(len(chosen['segK_only']), k)
        self.assertEqual(chosen['segK_all'], chosen['segK_only'])
        self.assertEqual(len(chosen['uniform_K']), k)

    def test_single_frame_spread(self):
        self.assertEqual(ft.spread([40]), dict(span=0, min_gap=0, max_gap=139, thirds_covered=1))
        self.assertEqual(ft.spread([10, 100]), ft.fg.spread([10, 100]))

    def test_comparisons_valid(self):
        for _, a, b in ft.comparisons():
            self.assertIn(a, ft.ARMS)
            self.assertIn(b, ft.ARMS)


if __name__ == '__main__':
    unittest.main()
