import unittest

import numpy as np

from script_core import frame_seg as fg
from script_core import frame_seg_q as fq
from tests.test_frame_seg import blocks


class FrameSegQuestionTest(unittest.TestCase):
    def test_one_question_best_per_segment_then_fill(self):
        sim = np.zeros(180); sim[100] = 1.0; sim[10] = 0.5
        chosen, info = fq.select(blocks([60, 30, 90]), sim)
        self.assertEqual(info['k'], 3)
        self.assertIn(100, chosen['segK_qcover']); self.assertIn(10, chosen['segK_qcover'])
        self.assertEqual(len(chosen['segK_qcover']), 16)
        self.assertEqual(chosen['segK_qcover'], chosen['segK_qall'])
        self.assertEqual(len(chosen['seg16_qbest']), 16)

    def test_edges_excluded_like_medoid(self):
        sim = np.zeros(180); sim[60] = 1.0           # first second of segment (60, 90)
        self.assertNotEqual(fq.question_best(sim, 60, 90), 60)
        self.assertEqual(fq.candidates(60, 90), list(range(61, 89)))

    def test_flat_similarity_is_centre(self):
        self.assertEqual(fq.question_best(np.zeros(180), 60, 90), 74)

    def test_same_segments_as_frame_seg(self):
        x = blocks([6] * 30, dim=32)
        chosen, info = fq.select(x, np.random.default_rng(0).random(180))
        _, ref = fg.select(x, [(0, 180)])
        self.assertEqual(info['bounds_k'], ref['bounds_k'])
        self.assertGreater(info['k'], 16)
        self.assertEqual(len(chosen['segK_qall']), info['k'])
        self.assertEqual(chosen['segK_qcover'], chosen['seg16_qbest'])

    def test_comparisons_valid(self):
        for _, a, b in fq.comparisons():
            self.assertIn(a, fq.ARMS); self.assertIn(b, fq.ARMS)


if __name__ == '__main__':
    unittest.main()
