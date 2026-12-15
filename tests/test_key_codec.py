import unittest

import numpy as np

from script_core.key_codec import DIM, hadamard, layout, pack, unpack
from script_core.packet_key8 import quantize


class TestPackedKeys(unittest.TestCase):
    def test_transform_is_orthogonal(self):
        eye = np.eye(DIM, dtype=np.float32)
        np.testing.assert_array_equal(hadamard(hadamard(eye)), eye)
        np.testing.assert_array_equal(hadamard(eye) @ hadamard(eye).T, eye)

    def test_roundtrip_and_batch_independence(self):
        x = np.random.default_rng(44).normal(size=(11, DIM)).astype("f4")
        x[0, :128] = 0
        v = x / np.linalg.norm(x, axis=1, keepdims=True)
        for bits in [4, 6, 8]:
            for mode in ["mix", "max", "sqrt", "block"]:
                raw = pack(x, bits, mode)
                self.assertEqual(raw.shape, (len(x), layout(bits, mode)))
                self.assertEqual(
                    raw.nbytes, len(x) * (bits * 96 + (24 if mode == "block" else 0))
                )
                np.testing.assert_array_equal(raw[:1], pack(x[:1], bits, mode))
                observed = unpack(raw.copy(), bits, mode)
                np.testing.assert_allclose(
                    np.linalg.norm(observed, axis=1), 1, rtol=1e-6
                )
                self.assertTrue(np.all(np.sum(observed * v, axis=1) > 0.95))
        np.testing.assert_array_equal(
            pack(x, 8, "max").astype(int) - 127, np.stack([quantize(row) for row in x])
        )

    def test_bad_values(self):
        self.assertRaises(ValueError, pack, np.zeros((1, DIM)), 4, "max")
        self.assertRaises(
            ValueError, unpack, np.full((1, 576), 255, np.uint8), 6, "mix"
        )
        self.assertRaises(ValueError, unpack, np.zeros((1, 383), np.uint8), 4, "max")
