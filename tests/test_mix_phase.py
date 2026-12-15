import unittest

from script_core.mix_phase import variants


class TestMixPhase(unittest.TestCase):
    def test_fixed_rank(self):
        ts = [j + 0.05 for j in range(192)]
        original, v = variants(ts, [0] * 192)
        self.assertEqual(v["first"][8], 162.05)
        self.assertEqual(v["second"][9], 166.05)
        self.assertEqual(v["second"][:9], original[:9])

    def test_protected(self):
        for i in (161, 162):
            s = [0] * 192
            s[i] = 1
            original, v = variants(list(range(192)), s)
            self.assertIn(i, original)
            self.assertEqual(set(v), {"second"})
