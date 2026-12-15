import unittest

from script.audit_capacity_hit_scale import changes
from script.report_mid_capacity import ARMS, summarize
from script.report_suffix_qa import outcomes


class MidTest(unittest.TestCase):
    def test_interactions(self):
        raw = {k: [0.0, 1.0, -1.0, -2.0] for k in ARMS}
        raw["matched"] = [2.0, 1.0, -1.0, -2.0]
        rows = [{"key": str(i), **outcomes(raw, 0, ARMS)} for i in range(8)]
        report = summarize(rows)
        self.assertTrue(report["both"])
        self.assertEqual(report["tests"]["curvature"]["net"], -8)
        self.assertEqual(report["tests"]["interaction"]["net"], 8)
        raw["rotated"] = raw["matched"]
        rows = [{"key": str(i), **outcomes(raw, 0, ARMS)} for i in range(8)]
        report = summarize(rows)
        self.assertFalse(report["both"])
        self.assertTrue(report["passed"])

    def test_paired_gains(self):
        rows = []
        for i, (a, b) in enumerate([(0, 1), (1, 0), (1, 1), (0, 0)]):
            rows.append(
                {
                    "key": str(i),
                    "ok": {
                        "matched": a,
                        "matched_7": b,
                        "matched_fp": a,
                        "rotated": 1 - a,
                        "rotated_7": 1 - b,
                        "rotated_fp": 1 - a,
                    },
                }
            )
        s = changes(rows, "rotated")
        self.assertEqual((s["both_gain"], s["both_lose"], s["opposite"]), (1, 1, 2))
        self.assertEqual(s["interaction"], 0)
