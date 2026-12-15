import unittest

import numpy as np

from script.audit_gain_placement import expected, recent
from script.audit_retention_gain import attribute
from script_core.evidence_age import age_group, placement, sites


class PlacementTest(unittest.TestCase):
    def test_expected(self):
        table = recent(760, 50)
        for n, w, age in [(193, 1, 73), (312, 5, 185), (760, 11, 650)]:
            group = age_group(age)
            for delay in [None, 50]:
                if delay and age < 600:
                    continue
                r = {
                    "seconds": n,
                    "width": w,
                    "group": group,
                    "bounds": [n - age - w, n - age],
                    "trace": {
                        str(k): {"age_matched": placement(n, k, w, group)}
                        for k in [16, 64, 192]
                    },
                }
                for a, b in [(16, 64), (64, 192)]:
                    truth = []
                    for t in range(w, n + 1):
                        if age_group(n - t) != group:
                            continue
                        last = n if delay is None else t + delay
                        initial = any(t - w <= i < t for i in sites(t, a))
                        lo, hi = [
                            any(t - w <= i < t for i in sites(last, k)) for k in (a, b)
                        ]
                        truth.append(
                            [
                                bool(hi and not lo and initial),
                                bool(hi and not lo and not initial),
                            ]
                        )
                    np.testing.assert_allclose(
                        expected(r, a, b, delay, table), np.mean(truth, axis=0)
                    )

    def test_stages(self):
        for u, v, i, j, label in [
            (1, 1, 1, 1, "both"),
            (1, 1, 0, 1, "preserved"),
            (0, 1, 0, 1, "new_capture"),
            (1, 1, 0, 0, "both_evicted"),
            (0, 1, 0, 0, "new_then_evicted"),
            (0, 0, 0, 0, "both_absent"),
        ]:
            r = {
                "trace": {
                    "16": {"at_end_of_event": u, "at_query": i},
                    "64": {"at_end_of_event": v, "at_query": j},
                }
            }
            self.assertEqual(attribute(r, 16, 64, None), label)
