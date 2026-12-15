import unittest
from itertools import combinations

import numpy as np

from script.audit_history_distinction import placement_rate
from script.diagnose_long_memory import random_hit, retrieval_stats, summary
from script_core.online_retention import spread


class RetrievalTests(unittest.TestCase):
    def test_random(self):
        for m in range(9):
            samples = list(combinations(range(8), 3))
            expected = sum(any(i < m for i in sample) for sample in samples) / len(
                samples
            )
            self.assertAlmostEqual(random_hit(8, m, 3), expected)

    def test_trace(self):
        pool = list(range(32))
        first = pool[:16]
        last = pool[16:]
        records = []
        for region in [(0, 1), (16, 17), (50, 60)]:
            result = retrieval_stats(pool, first, region, [first, last])
            result.update(correct=True, raw16=False, text=False, key="video")
            records.append(result)
        report = summary(records)
        self.assertEqual(report["other_expected_hits"], 1.0)
        for k in ["shown", "missing_from_memory", "missed_by_selection"]:
            self.assertEqual(report[k]["n"], 1)
        with self.assertRaises(ValueError):
            retrieval_stats(first, last, (0, 1), [])

    def test_alignment(self):
        for n in (2, 10, 80):
            for total in (100, 254):
                for k in (1, 7, 16):
                    changed = np.arange(n) % 5 == 1
                    explicit = np.mean(
                        [
                            np.pad(changed, (j, total - n - j))[spread(total, k)].any()
                            for j in range(total - n + 1)
                        ]
                    )
                    self.assertEqual(placement_rate(changed, n, total, k), explicit)
