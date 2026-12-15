import itertools
import unittest
import numpy as np
from script.audit_lv_answers import verify
from script.report_index_route import stat


class AuditTest(unittest.TestCase):
    def test_statistics(self):
        keys = ["b", "c", "d", "b", "a", "e", "f", "f"]
        x = np.array([12, -24, 6, 12, -8, 0, 12, -12])
        a = np.zeros((8, 25), int)
        for i, n in enumerate(x):
            a[i, : abs(n)] = np.sign(n)
        report = stat(keys, a)
        verify(keys, x, 24, report["mean_rule"])
        verify(keys, a[:, 0], 1, report["bf16"])
        verify(keys, a[:, 24], 1, report["projection"])
        weights = [x[np.array(keys) == k].sum() for k in set(keys)]
        exact = np.mean(
            [
                abs(np.dot(sign, weights)) >= abs(x.sum())
                for sign in itertools.product([-1, 1], repeat=len(weights))
            ]
        )
        self.assertAlmostEqual(exact, report["mean_rule"]["p"])
        with self.assertRaises(AssertionError):
            verify(keys, -x, 24, report["mean_rule"])
