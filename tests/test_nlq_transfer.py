import unittest

from script.report_nlq_transfer import random_hit, rotation


class TestNLQ(unittest.TestCase):
    def test_rotation(self):
        self.assertEqual(rotation(["b", "c", "a"]), {"a": "b", "b": "c", "c": "a"})
        self.assertEqual(rotation(["a"]), {"a": "a"})

    def test_chance(self):
        self.assertEqual(random_hit(0), 0)
        self.assertAlmostEqual(random_hit(1), 16 / 192)
        self.assertAlmostEqual(random_hit(2), 1 - (176 / 192) * (175 / 191))
        self.assertEqual(random_hit(177), 1)
        with self.assertRaises(ValueError):
            random_hit(193)


class TestNLQIndependent(unittest.TestCase):
    def test_time_grid(self):
        import numpy as np

        from script.check_nlq_transfer import compare

        scores = np.tile(np.arange(192, dtype=float), (3, 1))
        scores[0] *= -1
        scores[2] *= 0
        valid, hits, order = compare(
            scores, np.arange(192), [(0, 1 / 3), (191 / 3, 64), (16 / 3, 17 / 3)]
        )
        np.testing.assert_array_equal(valid.sum(1), [1, 1, 1])
        np.testing.assert_array_equal(hits, [[1, 0, 1], [0, 1, 0], [0, 0, 0]])
        self.assertEqual(order[2, 0], 0)

    def test_stages(self):
        from script.check_nlq_transfer import decomposition

        self.assertEqual(decomposition(True, True, False), "ranking")
        self.assertEqual(decomposition(True, False, False), "storage")
        self.assertEqual(decomposition(False, False, False), "sampling")
        self.assertEqual(decomposition(True, True, True), "hit")
        with self.assertRaises(ValueError):
            decomposition(True, False, True)
