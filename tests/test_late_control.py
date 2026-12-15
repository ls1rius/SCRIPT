import unittest

import numpy as np

from script.run_late_control import metrics, outcomes, scoring


class TestControl(unittest.TestCase):
    def test_independent(self):
        a = {
            "first8": np.array([1.0, 3.0, 0.0]),
            "last8": np.array([0.0, 5.0, 0.0]),
            "spread16": np.array([0, 1, 0]),
            "gray": np.zeros(3),
        }
        b = dict(a, last8=np.zeros(3))
        self.assertEqual(scoring(a)["contrast"], 0)
        self.assertEqual(scoring(b)["contrast"], 1)
        self.assertEqual(scoring(a)["control"], 1)
        q = {"answer_a": "A", "answer_b": "B"}
        rows = [outcomes(str(i), [a, b], q) for i in range(6)]
        result = metrics(rows)
        self.assertEqual(result["paired"]["control"]["sign_flip_p"], 0.03125)
        self.assertEqual(result["counts"]["contrast"]["single"], 12)
        self.assertEqual(result["counts"]["first8"]["same"], 6)

    def test_ties(self):
        a = {k: np.array([0.0, 0.0]) for k in ["first8", "last8", "spread16"]}
        self.assertEqual(set(scoring(a).values()), {0})
        self.assertIn("weight0.25", scoring(a))
