from collections import Counter
from itertools import permutations
from unittest import TestCase

from script.audit_lv_endpoint import allocations
from script.report_twin_which import paired


class EndpointAuditTest(TestCase):
    def test_exact_null(self):
        deltas = [(1, -1), (0, 0), (-1, 1), (1, 1), (-1, 0)]
        for labels in ("00000", "00001", "01122", "22222"):
            actual = Counter(
                sum((0, *d)[int(i)] for d, i in zip(deltas, assignment))
                for assignment in set(permutations(labels))
            )
            self.assertEqual(
                allocations(deltas, labels.count("1"), labels.count("2")), actual
            )

    def test_duplicate_stems_flip_together(self):
        self.assertEqual(paired(["a", "a", "b"], [0.5, 0.5, 1])["p"], 0.5)
        self.assertEqual(paired(["a", "a", "b"], [0.5, -0.5, 0])["p"], 1)
