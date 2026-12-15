import itertools
import unittest

import numpy as np

from script_core.cell_geometry import coverage, own_other, recenter
from script_core.gap_floor import certified, controls, gap_sums, select


class GapTest(unittest.TestCase):
    def test_exact_start_integration(self):
        # All breakpoints lie on half ticks. Midpoint quadrature is exact here.
        for ts in ([0, 3, 7], [1, 2, 3], [2, 3, 8]):
            for d in np.arange(0, 9, 0.5):
                for cycle in (True, False):
                    start = np.arange(0.25, 9 if cycle else 9 - d, 0.5)
                    z = np.asarray(ts)[None, :] - start[:, None]
                    good = z % 9 < d if cycle else (z >= 0) & (z < d)
                    self.assertAlmostEqual(
                        coverage(ts, d, 9, cyclic=cycle), good.any(1).mean()
                    )
        self.assertEqual(coverage([0], 9, 9), 1)
        self.assertEqual(recenter(8, 9, 9, 4), (5, 9))
        self.assertEqual(recenter(0, 1, 9, 4), (0, 4))
        with self.assertRaises(ValueError):
            coverage([0, 4, 4], 2, 5)
        with self.assertRaises(ValueError):
            coverage([0, 5], 3, 5)
        np.testing.assert_equal(
            own_other([[0, 1], [1, 1], [1, 0]], 0), [[0, 1], [1, 0.5]]
        )

    def test_majorization(self):
        cases = np.array(list(itertools.combinations(range(7), 3)))
        prefix = gap_sums(cases, 7)
        mark = np.stack([coverage(cases, d, 7) for d in range(7)], axis=1)
        for i, x in enumerate(cases):
            for j, y in enumerate(cases):
                test = certified(x, y, 7)
                self.assertEqual(test, bool((prefix[i] <= prefix[j]).all()))
                self.assertEqual(test, bool((mark[i] >= mark[j] - 1e-12).all()))

    def test_all_legal_swaps(self):
        rng = np.random.default_rng(24)
        for _ in range(30):
            t = np.sort(rng.choice(50, 10, replace=False))
            s = rng.integers(-3, 5, size=10)
            initial = rng.choice(10, 4, replace=False)
            chosen, steps = select(t, 50, s, initial)
            current = set(initial)
            n = 0
            while True:
                choices = []
                for new in set(range(10)) - current:
                    for old in current:
                        updated = sorted(current - {old} | {new})
                        if s[new] > s[old] and certified(
                            t[updated], np.sort(t[initial]), 50
                        ):
                            choices.append((s[old] - s[new], new, old))
                if not choices:
                    break
                _, new, old = min(choices)
                current = current - {old} | {new}
                n += 1
            self.assertEqual(n, steps)
            self.assertEqual(chosen.tolist(), sorted(current))
            changed = len(current - set(initial))
            other = controls(s, initial, changed)
            self.assertEqual(len(set(other) & set(initial)), 4 - changed)
            self.assertGreaterEqual(s[other].sum(), s[chosen].sum())

    def test_validation(self):
        for args in [
            ([3, 2, 1], 5, [3, 2, 1], [0]),
            ([1, 2], 2, [1, 0], [0]),
            ([1, 2], 6, [1, np.nan], [1]),
            ([1, 2], 5, [1, 1], [0, 0]),
        ]:
            with self.assertRaises(ValueError):
                select(*args)


class GapReportTest(unittest.TestCase):
    def test_all_durations_cross_check(self):
        from script.check_gap_floor import independent, lengths

        rng = np.random.default_rng(37)
        for _ in range(12):
            t = np.sort(rng.choice(300, 90, replace=False))
            first = rng.choice(len(t), 16, replace=False)
            z = rng.integers(-10, 10, len(t))
            out, n = select(t, 300, z, first)
            verified, m, _ = independent(t, 300, z, first)
            np.testing.assert_array_equal(out, verified)
            self.assertEqual(n, m)
            width = np.arange(301)
            measured = lengths(t[out], width, 300)
            self.assertTrue((measured >= lengths(np.sort(t[first]), width, 300)).all())

    def test_qa_requires_both(self):
        from script.run_gap_qa import NEW, OLD, summarize

        rows = []
        for i in range(10):
            scores = {a: int(a in ("floor", "equal")) for a in OLD + NEW}
            rows.append({"key": str(i), "ok": scores})
        result = summarize(rows)
        self.assertTrue(result["passed"])
        self.assertFalse(result["supports_constraint"])
        for row in rows:
            row["ok"]["equal"] = 0
        self.assertTrue(summarize(rows)["supports_constraint"])
