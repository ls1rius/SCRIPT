import itertools
import unittest

from script.audit_frequency_ceiling import eligible, ends, expected
from script.bound_deferred_transfer import check_intervals


class TestCeilings(unittest.TestCase):
    def test_exact_random_expectation(self):
        n = 10
        drops = [None, None, None, 0, 3, 1, 4, 5, 7, 8]
        last = ends(n, drops)
        for first, gap in itertools.product((1, 3, 6, 10), (1, 2, 3, 16)):
            p = 1 / gap
            total = 0
            times = list(range(first + 1, n))
            for flags in itertools.product((0, 1), repeat=len(times)):
                stops = {t for t, on in zip(times, flags, strict=True) if on} | {
                    first,
                    n,
                }
                skip = eligible(last, stops)
                actual = sum(
                    all(t <= i or t > j for t in stops) for i, j in enumerate(last)
                )
                self.assertEqual(actual, skip)
                total += skip * p ** sum(flags) * (1 - p) ** (len(times) - sum(flags))
            self.assertAlmostEqual(expected(last, gap, first), total)

    def test_query_rounding(self):
        # Unskippable arrivals from different intervals cannot share a batch.
        vals = check_intervals(
            [(5000, 3000)] * 10,
            [None] * 10,
            {1, 6, 10},
            8,
            [{"max_skip": 0, "prices": []}] * 3,
        )
        self.assertEqual(vals["min_encoded"], 10)
        self.assertEqual(vals["min_inputs"], 16)
