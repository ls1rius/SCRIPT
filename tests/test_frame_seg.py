import unittest

import numpy as np

from script_core import frame_seg as fg


def blocks(lengths, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, n in enumerate(lengths):
        centre = np.zeros(dim); centre[i % dim] = 1.0; centre[(i + 3) % dim] = 0.3 * (i // dim)
        rows += [centre + 0.01 * rng.standard_normal(dim) for _ in range(n)]
    return np.array(rows)


class FrameSegTest(unittest.TestCase):
    def test_dp_finds_block_boundaries(self):
        x = fg.normalize(blocks([60, 30, 90]))
        totals, bounds = fg.segment_all(x, max_k=10)
        self.assertEqual(bounds[3], [(0, 60), (60, 90), (90, 180)])
        self.assertEqual(fg.choose_k(totals), 3)

    def test_min_length(self):
        x = fg.normalize(blocks([1, 179]))
        _, bounds = fg.segment_all(x, max_k=5)
        self.assertTrue(all(b - a >= fg.MIN_LEN for bs in bounds.values() for a, b in bs))

    def test_medoid_inside_and_not_boundary(self):
        x = fg.normalize(blocks([60, 30, 90]))
        m = fg.medoid(x, 60, 90)
        self.assertTrue(61 <= m <= 88)

    def test_few_scenes_fill_to_16(self):
        feats = blocks([60, 30, 90])
        chosen, info = fg.select(feats, [[0, 90], [90, 180]])
        self.assertEqual(info['k'], 3)
        for s in ('seg16_medoid', 'segK_cover', 'script_scene_cover', 'uniform16'):
            self.assertEqual(len(chosen[s]), 16)
        self.assertEqual(chosen['segK_all'], chosen['segK_cover'])
        self.assertEqual(chosen['uniform_matchK'], chosen['uniform16'])
        for a, b in ((0, 60), (60, 90), (90, 180)):
            self.assertTrue(any(a <= t < b for t in chosen['segK_cover']))

    def test_many_scenes_exceed(self):
        feats = blocks([6] * 30, dim=32)
        chosen, info = fg.select(feats, [[0, 180]])
        self.assertGreater(info['k'], 16)
        self.assertEqual(len(chosen['segK_all']), info['k'])
        self.assertEqual(len(chosen['uniform_matchK']), info['k'])
        self.assertEqual(chosen['segK_cover'], chosen['seg16_medoid'])

    def test_comparisons_valid(self):
        for _, a, b in fg.comparisons():
            self.assertIn(a, fg.ARMS); self.assertIn(b, fg.ARMS)


if __name__ == '__main__':
    unittest.main()
