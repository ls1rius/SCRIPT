import unittest
import numpy as np
from script_core.lv_journal import DTYPE
from script_core.lv_linked_read import links, select


class Linked(unittest.TestCase):
    def test_versions(self):
        r = np.zeros(14, DTYPE)
        r["raw"][:, 2] = [1, 1, 1, 2, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1]
        r["state"][:, 2] = [0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 0, 1]
        r["reset"][[0, 12]] = 1
        out = links(r, np.array([0, 2, 3, 6, 9, 11, 12]))
        np.testing.assert_array_equal(out["L"][:, 2], [0, 1, 0, 2, 0, 1, 1])
        np.testing.assert_array_equal(out["M"][:, 2], [0, 0, 0, 0, 0, 1, 1])

    def test_eligible_and_fallback(self):
        base = np.arange(22)
        valid = np.ones(22, bool)
        for a in "LMXG":
            z, n = select(base, base, valid, a)
            self.assertEqual(n, 4)
            self.assertEqual(len(set(z)), 16)
            np.testing.assert_array_equal(z[:12], base[:12])
        self.assertEqual(select(base, base, valid, "X")[0][12], 16)
        valid[12:20] = False
        for a in "LMXG":
            z, n = select(base, base, valid, a)
            self.assertEqual(n, 2)
            self.assertEqual(set(z[12:]), {20, 21, 12, 13})
