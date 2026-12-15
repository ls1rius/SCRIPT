import itertools
import unittest

import numpy as np

from script_core.tail_endpoint import positions, readout


class TestEnd(unittest.TestCase):
    def test_exact(self):
        for w in range(1, 10):
            for h in range(1, w + 2):
                for q in range(w + 1):
                    all_sets = list(itertools.combinations(range(w), q))
                    ix = np.asarray([(-h, *s) for s in all_sets])
                    d = np.arange(w)[None, :, None] - ix[:, None, :]
                    nearest = np.where(d >= 0, d, 2 * w + 2).min(2)
                    counts = (nearest[:, :, None] < np.arange(1, w + 1)).sum(1)
                    optimal = tuple(
                        s
                        for s, b in zip(
                            all_sets, (counts == counts.max(0)).all(1), strict=True
                        )
                        if b
                    )
                    self.assertEqual(positions(q, h, w), optimal, (q, h, w))

    def test_lists(self):
        rng = np.random.default_rng(73)
        for q in range(17):
            z = rng.normal(size=192)
            z[160 : 160 + q] += 100
            z[: 160 - q] += 10
            h, options, s = readout(np.arange(192), z)
            self.assertEqual(len(h), 16 - q)
            for m, v in s.items():
                self.assertEqual(sorted(set(v)), v.tolist())
                self.assertEqual(v[: len(h)].tolist(), h.tolist())
                self.assertEqual(len(v), 16)
                if q and m in ("opening", "left"):
                    self.assertEqual(v[len(h)], 160)
            best = max(z[160:][a].sum() for a in options)
            self.assertAlmostEqual(z[s["endpoint"][len(h) :]].sum(), best)

    def test_errors(self):
        for args in [(1, 0), (33, 1), (-1, 3)]:
            with self.assertRaises(ValueError):
                positions(*args)
        with self.assertRaises(ValueError):
            readout(np.arange(192) * 2, np.zeros(192))


class EndControls(unittest.TestCase):
    def test_dp(self):
        from script.check_tail_endpoint import solve

        rng = np.random.default_rng(259)
        for _ in range(128):
            q, h = int(rng.integers(0, 17)), int(rng.integers(1, 33))
            z = rng.integers(-2, 3, size=32)
            expected = min(positions(q, h), key=lambda a: -sum(z[i] for i in a))
            self.assertEqual(solve(z, q, h), expected)

    def test_stats(self):
        from script.audit_tail_endpoint import summary

        x = {
            "global": [0] * 32,
            "endpoint": [1] * 8 + [0] * 24,
            "strata": [0] * 32,
            "opening": [0] * 32,
            "left": [0] * 32,
        }
        rows = [
            {
                "key": str(i // 2),
                "hits": x,
                "uniform": [0.5] * 32,
                "late": 0,
                "changed": [1] * 32,
            }
            for i in range(6)
        ]
        s = summary(rows)
        t = s["tests"]["global"]
        self.assertEqual(t["p"], 0.25)
        self.assertAlmostEqual(t["all_pp"], 800 / 601)
        self.assertEqual(t["by_eight_pp"], [100.0, 0.0, 0.0, 0.0])
        self.assertEqual(s["tests"]["uniform"]["mean"], -25.0)

    def test_qa_control(self):
        from script.endpoint_qa import ARMS, summarize
        from script.report_suffix_qa import outcomes

        rows = []
        for i, g in enumerate(["pilot", "replica", "jitter"]):
            x = {a: [2.0, 1.0, 1.0, 1.0] for a in ARMS}
            x["early_global"] = [1.0, 2.0, 1.0, 1.0]
            rows.append({"uid": i, "key": str(i), "group": g, **outcomes(x, 0, ARMS)})
        s = summarize(rows)
        self.assertEqual(s["fixed"]["tests"]["change_global"]["net"], 2)
        self.assertEqual(s["fixed"]["tests"]["late_global"]["net"], 0)
        self.assertFalse(s["primary"])
        self.assertFalse(s["specific"])
