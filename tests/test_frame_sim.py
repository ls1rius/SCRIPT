import unittest

from script_core import frame_sim as fs


class FrameSimTest(unittest.TestCase):
    def setUp(self):
        self.sim = [-abs(t - 100) / 100 for t in range(180)]        # peak at 100

    def test_sim16_is_top16_in_time_order(self):
        chosen, _ = fs.select(self.sim, list(range(0, 180, 2)))
        self.assertEqual(chosen['sim16'], list(range(92, 108)))
        self.assertEqual(chosen['uniform16'], fs.frame_times(16))

    def test_vt_sim16_only_from_videotree_seconds(self):
        vt = list(range(0, 180, 3))
        chosen, flags = fs.select(self.sim, vt)
        self.assertTrue(set(chosen['vt_sim16']) <= set(vt))
        self.assertEqual(chosen['vt_sim16'], sorted(fs.top_by_similarity(self.sim, vt)))
        self.assertTrue(set(chosen['vt_uniform16']) <= set(vt))
        self.assertFalse(flags['no_videotree'] or flags['videotree_short'])

    def test_fallbacks(self):
        chosen, flags = fs.select(self.sim, None)
        self.assertTrue(flags['no_videotree'])
        self.assertEqual(chosen['vt_sim16'], chosen['sim16'])
        self.assertEqual(chosen['vt_uniform16'], chosen['uniform16'])
        short = [0, 10, 170]
        chosen, flags = fs.select(self.sim, short)
        self.assertTrue(flags['videotree_short'])
        self.assertTrue(set(short) <= set(chosen['vt_sim16']))
        self.assertTrue(set(short) <= set(chosen['vt_uniform16']))
        for s in fs.SELECTIONS:
            self.assertEqual(len(set(chosen[s])), 16)

    def test_ties_go_to_earlier_second(self):
        flat = [0.0] * 180
        chosen, _ = fs.select(flat, None)
        self.assertEqual(chosen['sim16'], list(range(16)))

    def test_comparisons_and_evaluate(self):
        for _, a, b in fs.comparisons():
            self.assertIn(a, fs.ARMS)
            self.assertIn(b, fs.ARMS)
        dev, rest = [f'd{i}' for i in range(10)], [f'r{i}' for i in range(20)]
        gold = {u: 0 for u in dev + rest}
        right, wrong = [0.0, -9, -9, -9, -9], [-9, 0.0, -9, -9, -9]
        scores = {u: {a: wrong for a in fs.ARMS} for u in dev + rest}
        for u in dev + rest:
            scores[u]['qonly+vt_sim16'] = right
        v = fs.evaluate(scores, gold, dev, rest)
        row = next(x for x in v['comparisons'] if x['a'] == 'qonly+vt_sim16' and x['b'] == 'qonly+uniform16')
        self.assertTrue(row['helps_on_rest'])
        self.assertEqual(v['correct']['qonly+vt_sim16']['all'], 30)


if __name__ == '__main__':
    unittest.main()
