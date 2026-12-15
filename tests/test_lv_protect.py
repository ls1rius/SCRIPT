import unittest
import numpy as np
from script.shift_lv_protect import offsets
from script.check_lv_protect import rebuild, expected
from script.report_lv_protect import random56, protect


class TestProtect(unittest.TestCase):
    def test_rotations(self):
        rng = np.random.default_rng(101)
        for count in range(17):
            perm = rng.permutation(460).tolist()
            h, add = perm[:16], perm[16 : 16 + count]
            groups = rng.integers(16, size=460)
            same = np.equal.outer(groups, groups)
            good = np.zeros(460, bool)
            good[h[13]] = True
            flags = offsets(h, add, same, good)
            self.assertEqual(set(rebuild(h, add, same)), set(protect(h, add, groups)))
            for i in (0, 1, 16, 230, 459):
                a = rebuild(h, add, np.roll(same, (-i, -i), (0, 1)))
                self.assertEqual(len(set(a)), 16)
                self.assertEqual(flags[i], good[a].any())

    def test_random(self):
        for n in range(3):
            c = list(range(16, 16 + n))
            h = list(range(16))
            for mask in range(256):
                good = np.zeros(18, bool)
                good[8:16] = np.unpackbits(np.uint8(mask))
                self.assertEqual(
                    random56(good, h, c),
                    56
                    * expected(
                        tuple(h[:8] + c), h[8:], 8 - n, set(np.flatnonzero(good))
                    ),
                )
