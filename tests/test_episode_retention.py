import random
import unittest

import numpy as np

from script.audit_episode_stream import evaluate, pixel_diff
from script_core.episode_retention import slots


class EpisodeTests(unittest.TestCase):
    def test_no_resurrection(self):
        rng = random.Random(1213)
        for cap in [3, 16, 192]:
            prev = {}
            seen = []
            i = 0
            for _ in range(66):
                seen.append(0)
                for _ in range(rng.randint(1, 80)):
                    seen[-1] += 1
                    for name, retained in slots(seen, cap).items():
                        self.assertEqual(sorted(set(retained)), retained)
                        self.assertLessEqual(len(retained), cap)
                        self.assertLessEqual(set(retained), prev.get(name, set()) | {i})
                        prev[name] = set(retained)
                    i += 1

    def test_boundary(self):
        ids = ["a", "b"]
        cases = {k + "_A": {"times": [j / 4 for j in range(20)]} for k in ids}
        meta = {
            k: {"evidence_intervals": {"A": [[0, 0.25]], "B": [[0, 0.25]]}} for k in ids
        }
        result = evaluate(ids, cases, meta, {"a": [19], "b": [0]})
        for r in result["mean_counts"].values():
            self.assertEqual(r["any_change"], 2)
            self.assertEqual(r["changed_coverage"], 1)
            self.assertEqual(r["covered"], 2)

    def test_codec(self):
        a = np.zeros((196, 336, 3), dtype=np.uint8)
        b = a.copy()
        b[0, 0, 0] = 1
        self.assertFalse(pixel_diff(a, b))
        self.assertTrue(pixel_diff(a, 255 - b))
