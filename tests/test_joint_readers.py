import itertools
import unittest

import numpy as np

from script.audit_joint_readers import decompose, summarize


class TestJointReaders(unittest.TestCase):
    def test_all_outcomes(self):
        x = np.array(list(itertools.product((0, 1), repeat=4))).reshape(16, 2, 2)
        table, parts = decompose(x)
        self.assertEqual(table.tolist(), [[1, 2, 1], [2, 4, 2], [1, 2, 1]])
        for i, (base, compact) in enumerate(x):
            d = compact - base
            self.assertEqual(
                parts["joint"][i], 2 * (int(all(compact)) - int(all(base)))
            )
            self.assertEqual(parts["mean"][i], sum(d))
            if all(d):
                self.assertEqual(parts["other_wrong"][i], 0)
                self.assertEqual(parts["other_right"][i], 0)
                self.assertEqual(parts["same"][i], sum(d))
            elif any(d):
                self.assertEqual(parts["same"][i], 0)
                j = 0 if d[0] == 0 else 1
                name = "other_right" if base[j] else "other_wrong"
                self.assertEqual(parts[name][i], sum(d))

    def test_opposite_donor(self):
        x = np.zeros((3, 3, 2, 2), int)
        x[0, 0, 1] = 1
        x[0, 1, 0] = 1
        x[1, 0, 1, 1] = 1
        x[2, 2, 1] = [1, 1]
        x[2, 2, 0] = [1, 0]
        s = summarize(["a", "a", "b"], x)["tests"]
        self.assertEqual(s["joint"]["interaction"]["net"], 1)
        self.assertEqual(s["mean"]["interaction"]["net"], 1.75)
        for k in ("own", "donors", "interaction"):
            self.assertEqual(
                s["mean"][k]["net"],
                sum(s[t][k]["net"] for t in ("same", "other_wrong", "other_right")),
            )

    def test_wrong_shape(self):
        with self.assertRaises(ValueError):
            decompose(np.ones((2, 3, 2)))
        with self.assertRaises(ValueError):
            decompose(np.full((2, 2, 2), 2))
