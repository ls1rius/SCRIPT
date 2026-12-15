import unittest, numpy as np
from script_core.instance_mask import prepare, masks, scores


class TestMasked(unittest.TestCase):
    def test_direct(self):
        rng = np.random.default_rng(5)
        for h, w in [(6, 5), (7, 7), (8, 8), (13, 17)]:
            x = rng.integers(0, 256, (13, 17, 3), dtype=np.uint8)
            t = x[-h:, -w:].copy()
            m = masks(h, w)
            self.assertEqual(m["inner"].sum(), h * w // 2)
            self.assertEqual(m["outer"].sum(), h * w // 2)
            self.assertFalse((m["inner"] & m["outer"]).any())
            for mask in m.values():
                z, empty = scores(prepare(x), [t, t * 0], mask)
                self.assertTrue(np.isneginf(empty).all())
                self.assertAlmostEqual(z[-1, -1], 1)
                for i, j in np.ndindex(z.shape):
                    a = x[i : i + h, j : j + w][mask]
                    b = t[mask]
                    a = a - a.mean(0)
                    b = b - b.mean(0)
                    self.assertAlmostEqual(
                        z[i, j], (a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b)
                    )

    def test_hidden(self):
        x = np.random.default_rng(46).integers(0, 256, (196, 336, 3), dtype=np.uint8)
        for m in masks(45, 39).values():
            t = x[:45, :39].copy()
            alt = t.copy()
            alt[~m] = 255
            a, b = scores(prepare(x), [t, alt], m)
            np.testing.assert_array_equal(a, b)
            self.assertTrue(np.isneginf(scores(prepare(x * 0), [t], m)[0]).all())
