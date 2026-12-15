import unittest
import numpy as np
from script_core.lv_residual import residual, groups, project


class TestResidual(unittest.TestCase):
    def test_support(self):
        a = np.array([[1, 2, 3, 4], [0, 2, 0, -2]])
        y = residual(a, [(1, 3), (1, 3), (1, 3), (2, 4)])
        for i in range(3):
            other = np.delete(a[:, :3], i, axis=1)
            np.testing.assert_allclose(
                y[:, i], a[:, i] - (other.sum(1) - 2 * a.mean(1)) / 6
            )
        np.testing.assert_array_equal(y[:, -1], a[:, -1])
        np.testing.assert_allclose(y[0], residual(a[:1], [(1, 3)] * 3 + [(2, 4)])[0])

    def test_past(self):
        class M:
            def at(self, i):
                assert 0 <= i <= 5
                return (i, [9, 2, 1, 2, 1, 3][i], 4, 0, 0, 0, 5 if i else 0, 4)

        d = groups(M(), [0, 5])
        self.assertEqual(d["H"], [(9, 4), (1, 4)])
        self.assertEqual(d["X"], [(1, 4), (9, 4)])
        self.assertEqual(d["P"], [(9, 4), (5, 4)])

    def test_axis(self):
        x = np.eye(2)
        np.testing.assert_allclose(project(x, x, x), [[0.5, -0.5], [-0.5, 0.5]])
