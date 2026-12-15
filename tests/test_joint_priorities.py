import unittest

import numpy as np

from script.audit_inverse_priorities import from_tops, summarize
from script.audit_joint_twin import terms


class PriorityTest(unittest.TestCase):
    def test_top_sets(self):
        self.assertEqual(from_tops([1, 3], 3).sum(), 12)
        self.assertEqual(from_tops([0, 1, 2, 3], 1).sum(), 6)
        self.assertEqual(from_tops([1, 3], 2).sum(), 0)
        with self.assertRaises(ValueError):
            from_tops([], 3)

    def test_shared_priorities(self):
        x = np.zeros((4, 25, 6), int)
        x[0, :12, 1] = 1
        x[1, :, 4] = 1
        s = summarize(["a", "a", "b", "b"], x)
        self.assertEqual(s["own"]["common"]["net"], 0.5)
        self.assertEqual(s["interaction"]["common"]["net"], 1)
        self.assertEqual(s["interaction"]["range"], [0.5, 1.5])

    def test_pair_intersection(self):
        x = np.zeros((2, 3, 2, 720), int)
        x[0, 0, 1, :360] = 1
        x[1, 0, 1, 360:] = 1
        x[:, 1, 0] = 1
        x[0, 2, 1] = 1
        x[1, 2, :] = 1
        z = terms(x)
        self.assertEqual(z["joint"].mean(1).tolist(), [0, -1, 1])
        self.assertEqual(z["same_flip"].mean(1).tolist(), [0, -1, 0])
        self.assertEqual(z["difference"].mean(1).tolist(), [0, 0, -1])
