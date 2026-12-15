import unittest

import numpy as np

from script.report_compact_eva import hit_breakdown, localization, summarize_hits
from script.run_compact_eva import choices


class CompactTest(unittest.TestCase):
    def test_factorial(self):
        grid = list(range(192))
        cases = ["z", "d", "r"]
        scores = np.zeros((3, 192))
        for i in range(3):
            scores[i, i * 32 : i * 32 + 16] = 1
        views = choices("test", cases, grid, scores, scores[:, ::-1])
        for i, u in enumerate(cases):
            a = views[u]
            self.assertEqual(a["clip"], list(range(i * 32, i * 32 + 16)))
            self.assertNotEqual(a["clip"], a["rot_clip"])
            donor = next(v for v in cases if views[v]["clip"] == a["rot_clip"])
            self.assertEqual(a["rot_eva"], views[donor]["eva"])
        self.assertEqual(len({tuple(r["rot_clip"]) for r in views.values()}), 3)

    def test_tie_and_invalid(self):
        z = np.zeros((2, 192))
        t = list(range(192))
        self.assertEqual(choices("k", ["a", "b"], t, z, z)["a"]["eva"], t[:16])
        z[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            choices("k", ["a", "b"], t, z, z)

    def test_hit(self):
        views = {"clip": [90], "eva": [91], "rot_clip": [0], "rot_eva": [181]}
        loc = localization([90, 91], [0, 90, 91, 181], views)
        self.assertEqual(loc["0"], dict.fromkeys(views, False) | {"clip": True})
        self.assertTrue(loc["90"]["rot_clip"])
        self.assertFalse(loc["90"]["rot_eva"])
        rows = [
            {"key": "v", "location": loc, "ok": {"clip": 0, "eva": 1}},
            {"key": "x", "location": {}},
        ]
        summary = summarize_hits(rows)["short"]["0"]
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["tests"]["interaction"]["net"], -1)
        self.assertEqual(hit_breakdown(rows)["10"]["gained"], 1)
