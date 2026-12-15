import unittest

import numpy as np

from script.audit_causal_cuts import compare, replay, select
from script.audit_window_alignment import expected
from script_core.causal_cuts import MAX_BYTES, CutMemory, distances, segments, signature
from script_core.long_memory import CAPACITY


class TestStreamingDetector(unittest.TestCase):
    def test_prefix_replay(self):
        self.assertLessEqual(MAX_BYTES, CAPACITY)
        a = np.zeros((196, 336, 3), dtype=np.uint8)
        bank = [a, a + 128, a + 255]
        h = []
        state = CutMemory(0.4)
        prev = set()
        for i in range(530):
            image = bank[(i // 13 + i // 47) % 3]
            h.append(signature(image))
            x = np.array(h)
            detected = segments(
                np.flatnonzero(distances(x[:-1], x[1:]) >= 0.4) + 1, i + 1
            )
            live = set(state.push(image))
            self.assertEqual(live, select(detected))
            self.assertTrue(live <= prev | {i})
            self.assertEqual(state.sizes, detected)
            prev = live
        self.assertEqual(len(segments(range(1, 40000), 40000)), 192)

    def test_join_detection(self):
        ids = ["x", "y", "z"]
        cases = {}
        hist = {}
        meta = {}
        for j, uid in enumerate(ids):
            for side in "AB":
                k = uid + "_" + side
                cases[k] = {"times": list(range(100))}
                hist[k] = np.zeros((100, 64), dtype=np.uint16)
                hist[k][:, j] = 4116
            meta[uid] = {"evidence_intervals": {s: [[0, 1]] for s in "AB"}}
        report = replay(ids, hist, meta, cases, {u: [0] for u in ids}, 0.4)
        self.assertEqual(report["all_A_cut_totals"]["correct"], 6)
        self.assertEqual(report["mean_counts"]["detected"]["common_coverage"], 3)

    def test_common_does_not_use_different_timestamps(self):
        r = compare(
            {1, 3}, {1, 4}, 3, [0.0, 1.0], {"A": [[0, 2]], "B": [[0, 2]]}, [0, 1]
        )
        self.assertEqual(r["common_coverage"], 0)
        self.assertEqual(r["own_coverage"], 1)

    def test_placement(self):
        for n in range(1, 60):
            times = [i + 0.2 for i in range(n) if (i * i + 2 * i) % 17 < 5]
            for w in range(1, n + 1):
                exact = sum(
                    any(i <= t < i + w for t in times) for i in range(n - w + 1)
                ) / (n - w + 1)
                self.assertAlmostEqual(expected(times, n, w), exact)
