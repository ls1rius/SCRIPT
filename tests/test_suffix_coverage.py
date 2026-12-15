import itertools
import unittest

import numpy as np

from script.check_suffix_coverage import independent
from script_core.suffix_coverage import dominates, select


def direct(values, span):
    # Exact lengths for integer ages: unit bins cover the union without overlaps.
    age = np.array([span - x for x in values])
    starts = np.arange(span) + 0.5
    widths = np.arange(1, span + 1)
    dist = age[:, None] - starts
    covered = ((dist > 0) & (dist <= widths[:, None, None])).any(axis=1)
    valid = (widths[:, None] + starts) <= span
    return (valid & covered).cumsum(axis=1)


class SuffixTest(unittest.TestCase):
    def test_horizons(self):
        for span in [6, 8]:
            cases = list(itertools.combinations(range(span), 3))
            lookup = {x: direct(x, span) for x in cases}
            for a, b in itertools.product(cases, repeat=2):
                self.assertEqual(
                    independent(a, b, span),
                    bool(np.all(lookup[a] >= lookup[b])),
                    (a, b),
                )
                self.assertEqual(
                    dominates(a, b, span), bool(np.all(lookup[a] >= lookup[b])), (a, b)
                )

    def test_search(self):
        rng = np.random.default_rng(717)
        for _ in range(50):
            z = rng.integers(-3, 4, size=9)
            first = rng.choice(9, 3, replace=False)
            cur = set(first)
            start = direct(first, 9)
            n = 0
            while True:
                feasible = []
                for i in range(9):
                    for j in cur:
                        if (
                            z[i] > z[j]
                            and i not in cur
                            and np.all(direct(cur - {j} | {i}, 9) >= start)
                        ):
                            feasible.append((z[j] - z[i], i, j))
                if not feasible:
                    break
                _, i, j = min(feasible)
                cur = cur - {j} | {i}
                n += 1
            got, count = select(np.arange(9), 9, z, first)
            self.assertEqual(got.tolist(), sorted(cur))
            self.assertEqual(count, n)

    def test_validation(self):
        for args in [
            ([1, 2], 3, [1, 0], [1, 1]),
            ([1, 2], 3, [np.inf, 0], [1]),
            ([0, 2], 2, [0, 1], [0]),
        ]:
            with self.assertRaises(ValueError):
                select(*args)
        with self.assertRaises(ValueError):
            dominates([1], [1, 2], 3)


class ReadoutTest(unittest.TestCase):
    def test_quota(self):
        from script.audit_locked_tail import quota

        self.assertEqual(
            quota([1] * 24, 10, 4).tolist(), list(range(12)) + list(range(14, 18))
        )
        self.assertEqual(
            quota(list(range(24)), 10, 4).tolist(),
            list(range(2, 14)) + list(range(20, 24)),
        )
        with self.assertRaises(ValueError):
            quota([1] * 24, 10, 1)

    def test_same_priorities(self):
        from script.report_suffix_qa import ARMS, outcomes, summarize

        rows = []
        for i, g in enumerate(("jitter", "pilot", "replica")):
            raw = {a: [2, 2, 0, 0] for a in ARMS}
            raw["early_full"] = [1, 3, 0, 0]
            row = outcomes(raw, 0)
            self.assertEqual(row["ok"]["early_full"], 0)
            self.assertEqual(row["ok"]["early_suffix"], 1)
            self.assertEqual(row["margin"]["early_suffix"], 0)
            rows.append(dict(key=str(i), group=g, **row))
        stats = summarize(rows)
        self.assertFalse(stats["primary"])
        self.assertFalse(stats["specific"])
        self.assertEqual(stats["fixed"]["tests"]["early_full"]["ties"]["positive"], 12)
