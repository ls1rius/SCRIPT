import math
import unittest

import numpy as np

from script.measure_online_delay import inclusion
from script_core.online_retention import (
    ChangePairs,
    IntervalWinners,
    OnlineFrameBank,
    hit,
    interventions,
    reservoir,
    spread,
)


class OnlineRetentionTests(unittest.TestCase):
    def check_next(self, prior, index, current, capacity):
        self.assertEqual(current, sorted(set(current)))
        self.assertEqual(len(current), min(index + 1, capacity))
        self.assertTrue(set(current) <= set(prior) | {index})

    def test_grid_causality_and_capacity(self):
        for k in (1, 2, 7, 16, 32, 128):
            prior = []
            for i in range(2049):
                current = spread(i + 1, k)
                self.check_next(prior, i, current, k)
                prior = current

    def test_merge_never_revives_evicted_payload(self):
        rng = np.random.default_rng(12)
        scores = rng.random(513)
        for k in (1, 7, 16, 32):
            memory = IntervalWinners(k)
            prev = []
            for i, score in enumerate(scores):
                memory.push(score)
                actual = memory.indices()
                self.check_next(prev, i, actual, k)
                anchors = spread(i + 1, k)
                expected = [
                    start + int(scores[start:stop].argmax())
                    for start, stop in zip(anchors, anchors[1:] + [i + 1])
                ]
                self.assertEqual(actual, expected)
                prev = actual

    def test_bank_copies_only_the_winners(self):
        bank = OnlineFrameBank(7, (2, 3, 3))
        payload = np.empty((2, 3, 3), dtype=np.uint8)
        for i in range(195):
            payload.fill(i)
            bank.push(i / 4, payload, float(i % 9))
            payload.fill(255)
            self.assertEqual(bank.frames.nbytes, 7 * 2 * 3 * 3)
            idx = []
            for j, time, view in bank.observations():
                idx.append(j)
                self.assertEqual(time, j / 4)
                self.assertFalse(view.flags.writeable)
                self.assertTrue(np.all(view == j))
            self.assertEqual(idx, bank.policy.indices())
        with self.assertRaises(ValueError):
            bank.push(0, payload)
        with self.assertRaises(ValueError):
            bank.push(110, payload.astype(np.float32))

    def test_reservoir(self):
        prev = []
        for i in range(200):
            current = reservoir(i + 1, 16, 42)
            self.check_next(prev, i, current, 16)
            prev = current
        for m in range(9):
            self.assertAlmostEqual(
                inclusion(8, m, 3), 1 - math.comb(8 - m, 3) / math.comb(8, 3)
            )

    def test_change_does_not_recall_evicted_frames(self):
        policy = ChangePairs(16)
        rng = np.random.default_rng(42)
        prior = []
        for i in range(200):
            policy.push(rng.integers(0, 256, (40, 64, 3), dtype=np.uint8))
            self.check_next(prior, i, policy.indices(), 16)
            prior = policy.indices()

    def test_half_open_intervals(self):
        self.assertFalse(hit([1], [(0, 1)]))
        self.assertTrue(hit([1, 2], [(1, 2), (2, 3)]))
        self.assertFalse(hit([1, 2], [(1, 2), (3, 4)]))

    def test_swap_control(self):
        ts = list(range(45))
        spans = [(3, 6), (3.5, 4.2), (14, 15), (20, 22)]
        base = list(range(0, 32, 2))
        # Remove the only candidate of the narrow target and a separate one.
        base.remove(4)
        base.remove(14)
        gold, control = interventions(ts, spans, base, 17)
        self.assertTrue(hit(gold, spans))
        self.assertEqual(len(gold), len(base))
        self.assertEqual(len(control), len(gold))
        self.assertEqual(set(base) - set(gold), set(base) - set(control))
        self.assertEqual(len(set(gold) - set(base)), 2)
        self.assertEqual(interventions(ts, [(80, 90)], base, 5), (base, base))


if __name__ == "__main__":
    unittest.main()
