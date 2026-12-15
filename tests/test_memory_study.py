import random
import unittest

import numpy as np
from PIL import Image

from script_core.event_windows import windows
from script_core.memory_resolution import MAX_RGB, ResolutionBank, allocation, shrink
from script_core.online_retention import spread


class StudyTests(unittest.TestCase):
    def test_counterfactual_inputs(self):
        times = [i / 4 for i in range(160)]
        ref = spread(len(times), 16)
        spans = [(0, 0.02), (0.01, 0.25), (11, 14), (20, 21), (39.8, 40)]
        out = windows(times, spans, ref, 1234)
        self.assertEqual(out, windows(times, spans, ref, 1234))
        for arm, idx in out.items():
            self.assertEqual(idx, sorted(set(idx)))
            self.assertEqual(len(idx), 16)
            self.assertTrue(0 <= idx[0] <= idx[-1] < len(times))
            if arm != "shifted":
                self.assertTrue({0, 50, 82, 159}.issubset(idx))
        with self.assertRaises(ValueError):
            windows(times, spans * 2, ref, 1234)

    def test_no_upgrades_or_revivals(self):
        previous = {}
        for n in range(1, 1001):
            idx, sizes = allocation(n)
            self.assertEqual(idx["mixed32_low"], idx["mixed32"])
            for arm, ids in idx.items():
                self.assertEqual(ids, sorted(set(ids)))
                self.assertLessEqual(sum(sizes[arm]), 1344)
                for i, s in zip(ids, sizes[arm]):
                    self.assertTrue(i == n - 1 or previous[arm][i] == s)
                previous[arm] = dict(zip(ids, sizes[arm]))

    def test_never_upgrade_past_frames(self):
        from script_core.memory_resolution import QualityAllocation

        rng = random.Random(1213)
        for mode in ("random", "constant", "increasing"):
            policy = QualityAllocation()
            previous = {}
            for i in range(1700):
                policy.push(
                    {"random": rng.random(), "constant": 1.0, "increasing": i}[mode]
                )
                current = dict(zip(sorted(policy.active), policy.sizes()))
                self.assertLessEqual(sum(current.values()), 1344)
                self.assertEqual(sum(t == 84 for t in current.values()), min(8, i + 1))
                for j, t in current.items():
                    if i != j:
                        self.assertLessEqual(t, previous[j])
                previous = current

    def test_replay_equivalence(self):
        rng = random.Random(1213)
        x = np.random.default_rng(1213).integers(
            0, 256, (105, 196, 336, 3), dtype=np.uint8
        )
        bank = {k: ResolutionBank(k) for k in allocation(1)[0]}
        for n, frame in enumerate(x, 1):
            for b in bank.values():
                b.push(n / 4, frame)
                self.assertLessEqual(b.payload_bytes, MAX_RGB)
            if n in (1, 41, 48, 105) or rng.random() < 0.04:
                idx, sizes = allocation(n)
                for k, b in bank.items():
                    self.assertEqual(
                        [int(4 * t) - 1 for t, _ in b.observations()], idx[k]
                    )
                    for (t, im), size in zip(b.observations(), sizes[k]):
                        orig = x[int(4 * t) - 1]
                        self.assertTrue(
                            np.array_equal(
                                im,
                                orig
                                if size == 84
                                else np.asarray(shrink(Image.fromarray(orig))),
                            )
                        )


if __name__ == "__main__":
    unittest.main()
