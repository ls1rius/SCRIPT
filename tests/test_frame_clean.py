import unittest

from script_core import frame_clean as fc


class FrameCleanTest(unittest.TestCase):
    def test_arms_pair_every_text_input_with_frames(self):
        self.assertEqual(len(fc.ARMS), 2 * len(fc.TEXT_ARMS))
        for a in fc.TEXT_ARMS:
            self.assertIn(a, fc.ARMS)
            self.assertIn(a + fc.FRAME_SUFFIX, fc.ARMS)

    def test_comparisons_cover_both_questions_with_and_without_frames(self):
        c = fc.comparisons()
        names = {(g, a, b) for g, a, b in c}
        self.assertIn(('1_q_filter/text', 'kept', 'full'), names)
        self.assertIn(('1_q_filter/frames', 'kept+F', 'full+F'), names)
        for p in ('R', 'Rp'):
            for s in ('orig', 'rq', 'rqo'):
                self.assertIn(('2_rank09/text', f'{p}_{s}', f'{p}_uniform'), names)
                self.assertIn(('2_rank09/frames', f'{p}_{s}+F', f'{p}_uniform+F'), names)
        for _, a, b in c:
            self.assertIn(a, fc.ARMS)
            self.assertIn(b, fc.ARMS)

    def test_evaluate_counts_and_criterion(self):
        dev, rest = [f'd{i}' for i in range(10)], [f'r{i}' for i in range(20)]
        gold = {u: 0 for u in dev + rest}
        right, wrong = [0.0, -9, -9, -9, -9], [-9, 0.0, -9, -9, -9]
        scores = {}
        for i, u in enumerate(dev + rest):
            scores[u] = {a: wrong for a in fc.ARMS}
            scores[u]['kept'] = right                    # kept beats full on every question
        v = fc.evaluate(scores, gold, dev, rest)
        self.assertEqual(v['correct']['kept']['all'], 30)
        self.assertEqual(v['correct']['full']['rest'], 0)
        row = next(x for x in v['comparisons'] if x['group'] == '1_q_filter/text')
        self.assertEqual((row['rest']['corrected'], row['rest']['regressed']), (20, 0))
        self.assertTrue(row['helps_on_rest'])
        row = next(x for x in v['comparisons'] if x['group'] == '1_q_filter/frames')
        self.assertFalse(row['helps_on_rest'])


if __name__ == '__main__':
    unittest.main()
