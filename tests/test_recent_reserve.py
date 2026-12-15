import unittest

import numpy as np

from script.audit_recent_reserve import grid, lifetimes
from script.audit_recent_stride import lifetime, strided


class Recent(unittest.TestCase):
    def test_no_resurrection_and_off_by_one(self):
        for w in (0, 16, 32, 192):
            end, writes = lifetimes(514, w)
            for n in (1, 191, 192, 193, 224, 384, 385, 514):
                self.assertEqual(grid(n, w), list(np.flatnonzero(end[:n] >= n)))
                self.assertEqual(writes[n], sum(end[:n] > np.arange(n)))
                if w == 32 and n >= 32:
                    self.assertIn(n - 32, grid(n, w))
        with self.assertRaises(ValueError):
            grid(3, -1)

    def test_warm_start(self):
        for s in (1, 2, 4, 8, 16):
            n = s * 192
            self.assertEqual(strided(n, 32, s), list(range(0, n, s)))
            self.assertEqual(set(strided(n + 1, 32, s)) - set(strided(n, 32, s)), {n})
            self.assertEqual(strided(n + s, 32, s), strided(n + 1, 32, s))
        with self.assertRaises(ValueError):
            strided(2000, 32, 3)

    def test_exposure(self):
        n = 510
        for s, w in ((1, 32), (2, 16)):
            end, _ = lifetime(n, w, s)
            for a, b in ((0, 1), (200, 201), (191, 225), (432, 439), (502, 510)):
                actual = sum(
                    any(a <= j < b for j in strided(t, w, s)) for t in range(b, n + 1)
                )
                self.assertEqual(actual, max(0, max(end[a:b]) - b + 1))
