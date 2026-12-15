import unittest

import numpy as np

from script_core import frame_seg as fg
from script_core import frame_seg_q as fq
from script_core import frame_v as fv
from tests.test_frame_seg import blocks


def run(lengths, sim=None, dim=8):
    x = blocks(lengths, dim=dim)
    sim = np.random.default_rng(1).random(180) if sim is None else sim
    return x, fv.select(x, sim, sim, sim)


class FrameVTest(unittest.TestCase):
    def test_base_v_equals_seg_q_all(self):
        for lengths, dim in (([60, 30, 90], 8), ([6] * 30, 32)):
            x = blocks(lengths, dim=dim)
            sim = np.random.default_rng(2).random(180)
            chosen, _ = fv.select(x, sim, sim, sim)
            ref, _ = fq.select(x, sim)
            self.assertEqual(chosen['v'], ref['segK_qall'])
            self.assertEqual(chosen['v_qo_cat'], chosen['v'])        # same similarity -> same frames

    def test_counts(self):
        _, (chosen, info) = run([6] * 30, dim=32)
        self.assertGreater(info['k'], 16)
        n = info['k']
        self.assertEqual(len(chosen['v']), n)
        for s in ('v_rel8', 'v_far8', 'uniform_v8'):
            self.assertEqual(len(chosen[s]), n + 8)
        for m in (4, 8):
            for s in (f'uniform{m}', f'seg{m}_medoid', f'seg{m}_qbest', f'vrank{m}'):
                self.assertEqual(len(chosen[s]), m)

    def test_vrank_picks_most_relevant_scenes(self):
        sim = np.zeros(180); sim[100] = 1.0; sim[40] = 0.9; sim[160] = 0.8; sim[10] = 0.7; sim[130] = 0.1
        x = blocks([30] * 6)
        chosen, info = fv.select(x, sim, sim, sim)
        self.assertEqual(info['k'], 6)
        self.assertEqual(chosen['vrank4'], [10, 40, 100, 160])
        self.assertEqual(len(chosen['vrank8']), 8)              # K = 6 <= 8 -> all scenes + fill
        self.assertTrue({10, 40, 100, 160}.issubset(chosen['vrank8']))

    def test_extra_relevant_frames_respect_cap_and_spacing(self):
        sim = np.zeros(180); sim[95:110] = np.linspace(1, .5, 15)
        x = blocks([30] * 6)
        chosen, info = fv.select(x, sim, sim, sim)
        added = sorted(set(chosen['v_rel8']) - set(chosen['v']))
        self.assertEqual(len(added), 8)
        scene = [fv.scene_of(info['bounds_k'], t) for t in added]
        self.assertLessEqual(max(scene.count(i) for i in set(scene)), info['rel8_scene_cap_used'])
        self.assertEqual(info['rel8_scene_cap_used'], fv.SCENE_CAP)  # 6 scenes x 2 >= 8, no raise
        allf = chosen['v_rel8']
        self.assertTrue(all(b - a >= fv.MIN_SPACING for a, b in zip(allf, allf[1:])))

    def test_cap_raised_only_when_scenes_are_too_few(self):
        x = blocks([90, 90])
        chosen, info = fv.select(x, np.random.default_rng(3).random(180), *[np.zeros(180)] * 2)
        self.assertEqual(info['k'], 2)
        self.assertEqual(info['rel8_scene_cap_used'], 4)
        self.assertEqual(len(chosen['v_rel8']), 24)

    def test_option_similarity(self):
        x = fg.normalize(np.eye(4)[[0, 1, 2, 3]])
        rows = fg.normalize(np.array([[1., 0, 0, 0], [0, 0, 1., 0]]))
        self.assertEqual(fv.option_similarity(x, rows, 'qo_max').tolist(), [1, 0, 1, 0])
        with self.assertRaises(ValueError):
            fv.option_similarity(x, rows, 'qo_cat')

    def test_comparisons_valid(self):
        for _, a, b in fv.comparisons():
            self.assertIn(a, fv.ARMS); self.assertIn(b, fv.ARMS)


if __name__ == '__main__':
    unittest.main()
