import unittest

from script.analyze_local_order import effects
from script.audit_readout_gains import distance, summarize


class Diagnostics(unittest.TestCase):
    def test_integer_bins(self):
        for val, wanted in [(0, 20), (19.99, 1), (20, 0), (20.99, 0), (21, 1), (22, 2)]:
            self.assertEqual(distance([val], [20, 21]), wanted)

    def test_breakdown(self):
        rows = []
        for x, y in [(0, 0), (0, 30), (5, 0), (10, 20)]:
            rows.append(
                {
                    "distance": {"a": x, "b": y},
                    "key": "key",
                    "cue": not x,
                    "ok": {"a": not x, "b": not y, "text": False},
                }
            )
        stats = summarize(rows, "a", "b")
        self.assertEqual(stats["all"]["net"], 0)
        self.assertEqual(stats["retrieved"]["0"]["a_only"]["net"], 1)
        self.assertEqual(stats["retrieved"]["10"]["a_only"]["n"], 2)
        self.assertEqual(stats["retrieved"]["30"]["both"]["n"], 4)

    def test_only_early_order(self):
        x = effects(
            {
                "spread16": 1,
                "early_rev": 0,
                "late_rev": 1,
                "within": 0,
                "first8": 1,
                "first8_rev": 0,
            }
        )
        self.assertEqual(x["early_order_average"], 1)
        self.assertEqual(x["late_order_average"], 0)
        self.assertEqual(x["early_x_late"], 0)
        self.assertEqual(x["late_context_change_in_early_effect"], 0)

    def test_video_flip(self):
        from itertools import product

        from script.audit_video_pairs import sign_flip

        for values in [
            [0] * 6,
            [3, 2, 0, -1, 1],
            [-4],
            [-2, 1, 3, -2, 2, -1],
            [1] * 4,
            [1] * 6,
        ]:
            simulated = [
                sum(i * j for i, j in zip(values, signs))
                for signs in product([-1, 1], repeat=len(values))
            ]
            self.assertEqual(
                sign_flip(values),
                sum(abs(s) >= abs(sum(values)) for s in simulated) / len(simulated),
            )

    def test_direction(self):
        from script.audit_order_direction import change, outcome

        self.assertEqual(outcome((0, 1), (1, 0)), "inverted")
        self.assertEqual(outcome((0, 0), (1, 0)), "same")
        self.assertEqual(outcome((0, 3), (1, 0)), "other")
        self.assertEqual(change(0.3, -0.5), "+1 to -1")
        self.assertEqual(change(0.001, -0.0000001), "+0 to +0")
