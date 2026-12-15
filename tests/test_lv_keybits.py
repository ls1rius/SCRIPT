import unittest
import numpy as np
from scipy.linalg import hadamard
from script_core.lv_keybits import BITS, SIGNS, unit, rotate, encode, decode


class TestBits(unittest.TestCase):
    def test_rot(self):
        x = np.random.default_rng(1).normal(size=(5, 768))
        y = rotate(x)
        np.testing.assert_allclose(
            y,
            ((x * SIGNS).reshape(-1, 256) @ hadamard(256) / 16).reshape(x.shape),
            atol=1e-10,
        )
        np.testing.assert_allclose(y @ y.T, x @ x.T, atol=1e-10)

    def test_bytes(self):
        x = np.random.default_rng(12).integers(-128, 128, (6, 768), dtype=np.int8)
        for m, b in BITS.items():
            buf = encode(x, m)
            self.assertEqual(buf, b"".join(encode(k, m) for k in x))
            self.assertEqual(len(buf), len(x) * b * 96)
            np.testing.assert_allclose(
                np.linalg.norm(decode(buf, m), axis=1), 1, atol=1e-6
            )
            with self.assertRaises(ValueError):
                decode(buf[:-1], m)
        with self.assertRaises(ValueError):
            decode(bytes([255]) * 384, "H")
        with self.assertRaises(ValueError):
            encode(x * 0, "S")
