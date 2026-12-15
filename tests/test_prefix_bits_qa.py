import unittest

import numpy as np

from script.audit_prefix_bits import digest, direct
from script.report_prefix_bits_qa import effects
from script.run_prefix_bits_qa import EIGHT, independent, render
from script_core.prefix_bits import SHAPE, packet


class TestBitReader(unittest.TestCase):
    def test_independent(self):
        for x in (
            np.zeros(SHAPE, np.uint8),
            np.random.default_rng(15).integers(0, 256, SHAPE, dtype=np.uint8),
        ):
            y, s = independent(x)
            self.assertLessEqual(len(packet(x, s)), EIGHT)
            self.assertTrue(all(len(packet(x, i)) > EIGHT for i in range(s)))
            np.testing.assert_array_equal(y, direct(x, s))

    def test_digest(self):
        x = np.full(SHAPE, 31, np.uint8)
        r = {"t": 1, "raw": digest(x), "shift": 3, "sha": digest(direct(x, 3))}
        np.testing.assert_array_equal(render([x], [r], [1])[0], direct(x, 3))
        for k in ("raw", "sha", "t"):
            with self.assertRaises(AssertionError):
                render([x], [dict(r, **{k: 0})], [1])

    def test_contrasts(self):
        x = {a + b: 0 for a in "EPFAG" for b in "NB"}
        x.update(FN=1, GB=1, PB=1)
        z = effects(x)
        self.assertEqual(z["PF_N"], -1)
        self.assertEqual(z["FG_N"], 1)
        self.assertEqual(z["PG_order"], 0)
        self.assertEqual(z["FG_order"], 2)
