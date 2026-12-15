"""Check slot matching, selection eligibility and paired scoring."""

import unittest

import numpy as np

from script.analyze_index_route import covers
from script.report_missed_evidence import describe
from script.run_missed_evidence import intervention


class EvidenceTest(unittest.TestCase):
    def test_coverage(self):
        self.assertTrue(covers(10, [5, 11], [6, 11]))
        self.assertTrue(covers(10, [5, 10, 11], [10]))
        self.assertFalse(covers(10, [5, 10, 11], [9, 11]))
        self.assertFalse(covers(10, [5, 11], [4, 9]))

    def test_tie_and_boundary(self):
        t = list(range(21))
        v, m = intervention(t, [1] * 21, t[:16], (16, 18))
        self.assertEqual(m["removed"], 15)
        self.assertEqual((m["target"], m["placebo"], m["stored"]), (16, 18, 2))
        self.assertEqual(v["target"], t[:15] + [16])
        self.assertEqual(v["placebo"], t[:15] + [18])
        self.assertEqual(m["gap"], 0)
        for interval in [(15, 16), (21, 28)]:
            self.assertIsNone(intervention(t, [1] * 21, t[:16], interval))

    def test_position_before_similarity(self):
        t = list(range(20))
        b = [i for i in t if i not in (1, 2, 4, 6)]
        z = [1 if i in b else 0.49 for i in t]
        z[1] = 0.5
        z[2] = 0.1
        v, m = intervention(t, z, b, (1, 2))
        self.assertEqual(m["placebo"], 2)
        self.assertEqual(len(set(v["placebo"]) & set(v["target"])), 15)
        z[2] = 2
        with self.assertRaises(ValueError):
            intervention(t, z, b, (1, 2))

    def test_distance_then_early(self):
        t = list(range(20))
        b = t[:15] + [19]
        scores = [2 if x in b else 1 for x in t]
        v, m = intervention(t, scores, b, (16, 17))
        self.assertEqual(m["placebo"], 15)
        self.assertNotIn(19, v["placebo"])
        with self.assertRaises(ValueError):
            intervention(t, scores, b, (15, 19))

    def test_shared_ties(self):
        x = np.zeros((3, 3, 25), int)
        x[0, 0, :12] = 1
        x[1, 2, :] = 1
        stats = describe(np.array(["a", "b", "b"]), x)
        self.assertEqual(stats["videos"], 2)
        self.assertEqual(stats["tests"]["target-placebo"]["mean_rule"]["net"], 0.5)
        self.assertEqual(stats["tests"]["target-base"]["mean_rule"]["net"], -0.5)
        self.assertEqual(stats["tests"]["placebo-base"]["mean_rule"]["net"], -1)
