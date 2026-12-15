import unittest

import numpy as np

from script_core.bin_quota import sweep
from script_core.eager_tail import EagerTail
from script_core.mixed_read import mixed
from script_core.recent_key8 import RecentKey8
from script_core.sealed_index import DIM, HEADER
from script_core.tail_trajectory import hit_curves, policies


class TailTest(unittest.TestCase):
    def test_replay(self):
        from script_core.pooled_key8 import LIMIT

        rng = np.random.default_rng(17)
        x = EagerTail()
        for i in range(720):
            p = HEADER.pack(i * 1000 + 25, 16) + b"t" * 16
            x.arrive(p, rng.standard_normal(DIM))
            if i % 89 == 0 or i in (190, 191, 192, 719):
                self.assertEqual(list(x.entries), x.sites(i + 1))
                self.assertLessEqual(x.size, LIMIT)
                self.assertEqual(x.size, len(x.dump()))
                self.assertEqual(RecentKey8.restore(x.dump(), 32).entries, x.entries)
        with self.assertRaises(ValueError):
            x.arrive(p, rng.standard_normal(DIM))

    def test_exact(self):
        rng = np.random.default_rng(123)
        z = np.vstack(
            (
                np.zeros(192),
                np.arange(192),
                rng.standard_normal((15, 192)),
                rng.integers(-2, 4, (20, 192)),
            )
        )
        a = policies(z)
        for i, scores in enumerate(z):
            curves = sweep(scores)
            q = sum(a["adaptive"][i] >= 160)
            for m, expected in [
                ("global", curves["adaptive"][0]),
                ("adaptive", curves["adaptive"][4]),
                ("matched", curves["top"][q]),
                ("mixed", mixed(list(range(192)), scores)),
                ("recent", curves["top"][16]),
                ("history", curves["top"][0]),
                ("stratified", curves["stratified"][4]),
                ("center", curves["center"][4]),
            ]:
                self.assertEqual(a[m][i].tolist(), expected, m)

    def test_reentry(self):
        times = np.tile(np.arange(192), (3, 1))
        z = np.zeros_like(times)
        z[1, 0] = -1
        h, _ = hit_curves(times, z, 0, 1)
        self.assertEqual(h["global"].tolist(), [True, False, True])
        times[1] += 2
        with self.assertRaises(ValueError):
            hit_curves(times, z, 0, 1)

    def test_summary(self):
        from script.report_tail_trajectory import summarize

        def bits(lags):
            return np.packbits(np.isin(np.arange(601), lags)).tobytes().hex()

        rows = [
            {
                "key": str(i),
                "probes": [0, 30, 600],
                "hits": {
                    "adaptive": bits([0, 1, 3]),
                    "global": bits([1, 3, 600]),
                    "available": bits(np.arange(601)),
                },
            }
            for i in range(3)
        ]
        s = summarize(rows)
        self.assertEqual(s["by_time"]["all"]["test"]["mean"], 0.0)
        self.assertAlmostEqual(s["break_even"], 32 / 601)
        self.assertEqual(s["reentry"], {"adaptive": 3, "global": 3, "available": 0})
        self.assertEqual(s["weighted"]["prior"]["mean"], 0.0)
        self.assertEqual(s["by_time"]["all"]["test"]["p"], 1.0)


class RankCheck(unittest.TestCase):
    def test_inclusive_ties(self):
        from script.check_tail_trajectory import compare

        rng = np.random.default_rng(2)
        z = rng.integers(-3, 4, size=(300, 192))
        inside = rng.random(z.shape) < 0.04
        records = compare(z, inside)
        for name, idx in policies(z).items():
            if name in records:
                np.testing.assert_array_equal(
                    records[name], np.take_along_axis(inside, idx, axis=1).any(1)
                )
