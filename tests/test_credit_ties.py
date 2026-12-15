import unittest

from script.report_credit_ties import analyze, choose, tied


class AllocationTieTest(unittest.TestCase):
    def test_tied_subset(self):
        self.assertEqual(choose([1, 1, 0, 0], [1, 2, 100, 99]), 1)
        self.assertEqual(choose([1, 2, 0, 0], [99, 2, 100, 99]), 1)

    def test_shared_priority(self):
        cases = []
        for i, v in enumerate([[1, 1, 0, 0], [0, 1, 2, 3]]):
            t = tied(v)
            tops = {"target": t, "greedy": t, "uniform": [1]}
            values = {a: int(0 in x) / len(x) for a, x in tops.items()}
            cases.append(
                {
                    "key": str(i),
                    "tops": tops,
                    "gold": 0,
                    "fraction": values,
                    "margin": values,
                    "probability": values,
                    "ok": {a: int(min(x) == 0) for a, x in tops.items()},
                }
            )
        result = analyze(cases)
        self.assertEqual(result["uniform"]["positive"], 12)
        self.assertEqual(result["uniform"]["ties_default_net"], 1)
        self.assertEqual(result["greedy"]["max"], 0)
        self.assertEqual(result["fractional"]["target"], 0.5)
