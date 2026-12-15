import unittest

from script_core import frame_sim_plus as fsp


class FrameSimPlusTest(unittest.TestCase):
    def setUp(self):
        self.sim = [-abs(t - 100) / 100 for t in range(180)]

    def test_pool_seconds(self):
        rows = [dict(intervals=[[2, 3], [10, 12]]), dict(intervals=[[179, 180]])]
        self.assertEqual(fsp.pool_seconds(rows), [2, 10, 11, 179])

    def test_selections(self):
        kept, direct = list(range(0, 180, 2)), [100, 50]
        chosen, flags = fsp.select(self.sim, list(range(0, 180, 3)), kept, direct)
        for s, n in fsp.COUNTS.items():
            self.assertEqual(len(set(chosen[s])), n)
            self.assertEqual(chosen[s], sorted(chosen[s]))
        self.assertTrue(set(chosen['script_sim16']) <= set(kept))
        self.assertTrue({100, 50} <= set(chosen['script_direct_sim16']))
        self.assertTrue(flags['short']['script_direct_sim16'])
        u16 = set(chosen['uniform16'])
        for s in ('u16_sim8', 'u16_vt_sim8', 'u16_script_sim8'):
            self.assertTrue(u16 <= set(chosen[s]))
        self.assertTrue(set(chosen['u16_vt_sim8']) - u16 <= set(range(0, 180, 3)))

    def test_empty_pools_fall_back_to_similarity(self):
        chosen, flags = fsp.select(self.sim, None, [], [])
        self.assertTrue(flags['no_direct'] and flags['no_videotree'])
        self.assertEqual(chosen['script_direct_sim16'], list(range(92, 108)))
        self.assertEqual(chosen['u16_vt_sim8'], chosen['u16_sim8'])

    def test_comparisons_valid(self):
        for _, a, b in fsp.comparisons():
            self.assertIn(a, fsp.ARMS)
            self.assertIn(b, fsp.ARMS)


if __name__ == '__main__':
    unittest.main()
