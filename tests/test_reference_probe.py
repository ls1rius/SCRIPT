import itertools
import unittest
from collections import Counter

import numpy as np

from script_core.rank_competition import compare_order, shared_random
from script_core.reference_probe import clock, selections


class ReferenceProbe(unittest.TestCase):
    def test_exact_random(self):
        for m, n, k in [(3, 3, 2), (4, 2, 1), (2, 2, 2)]:
            for a, b in itertools.product(range(m + 1), range(n + 1)):
                hits = set(range(a)) | set(range(m, m + b))
                out = Counter()
                for perm in itertools.permutations(range(m + n)):
                    sub = [i for i in perm if i < m]
                    large = bool(hits.intersection(perm[:k]))
                    old = bool(hits.intersection(sub[:k]))
                    out[
                        ("both" if large else "old_only")
                        if old
                        else ("large_only" if large else "neither")
                    ] += 1
                exact = shared_random(m, n, a, b, k)
                for key, val in exact.items():
                    self.assertAlmostEqual(val, out[key] / sum(out.values()))

    def test_lost(self):
        x = compare_order([2, 3, 4, 5, 6], [0, 1, 2], {1}, k=2)
        self.assertEqual(x["class"], "old_only")
        self.assertEqual(x["added_above"], 2)
        self.assertEqual(x["large_rank"], 4)

    def test_restoring_old_target(self):
        t = list(range(192))
        score = np.arange(192, dtype=float)
        sel, d = selections(192, t, score, [160, 166])
        self.assertTrue(d["read_old"])
        self.assertFalse(d["read_large"])
        self.assertTrue(d["same_slot"])
        self.assertIn(d["target"], sel["k64"])
        self.assertGreaterEqual(d["control_distance"], 30)
        self.assertEqual(len(set(sel["restored"]) & set(sel["control"])), 15)
        self.assertEqual(clock({"selections": sel}, "fixed_clock"), sel["restored"])
        self.assertEqual(
            sum(x != y for x, y in zip(sel["fixed_clock"], sel["restored"])), 1
        )

    def test_cannot_match_slot(self):
        score = [1.0] * 192
        score[40] = score[42] = 4.0
        sel, d = selections(192, list(range(192)), score, [41, 42])
        self.assertFalse(d["same_slot"])
        self.assertNotIn("fixed_clock", sel)
        self.assertNotIn(41, sel["control"])
        self.assertIn(41, sel["restored"])

    def test_absent_and_already_shown(self):
        for ab in [[0, 1], [200, 205]]:
            s, _ = selections(192, list(range(192)), [1.0] * 192, ab)
            self.assertEqual(set(s), {"k16", "k64", "k192"})
