import unittest

from script.report_capacity_scale import ARMS, summarize
from script.run_capacity_scale import join


class TestCapacityScale(unittest.TestCase):
    def test_preserve_order(self):
        t = list(range(16))
        rev = t[:1] + t[-2:0:-1] + t[-1:]
        s = {
            "prompt": "q",
            "presentation": {"small": t, "rotated": t},
            "selections": {"small": t, "rotated": t, "high16": t},
        }
        m = {
            "prompt": "q",
            "presentation": {"natural": t, "middle_rev": rev},
            "selections": {"high16": t},
        }
        self.assertEqual(join(s, m)["views"]["middle_rev"], rev)
        with self.assertRaises(ValueError):
            join(s, {**m, "prompt": "modified"})
        m["presentation"]["middle_rev"] = t[::-1]
        with self.assertRaises(AssertionError):
            join(s, m)

    def test_summary(self):
        rows = []
        for i in range(8):
            top = {a: ([0, 1] if a == "matched" else [1]) for a in ARMS}
            ok = {
                a + suffix: int(a == "matched" and suffix == "")
                for a in ARMS
                for suffix in ("", "_7", "_fp")
            }
            rows.append({"key": str(i), "ok": ok, "gold": 0, "top": top})
        r = summarize(rows)
        self.assertTrue(r["passes_both"])
        self.assertEqual(r["tests"]["rotated"]["projected"]["net"], 0)
        self.assertEqual(r["tests"]["small"]["positive"], 12)
        self.assertEqual(r["tests"]["small"]["scale_interaction"]["net"], 8)
