import random
import unittest

from script.audit_evidence_age import summarize
from script_core.evidence_age import DELAYS, age_group, placement, trace
from script_core.online_retention import spread


class AgeAudit(unittest.TestCase):
    def test_age_edges(self):
        self.assertEqual(
            [age_group(d) for d in (0, 599, 600, 1799, 1800, 3599, 3600)],
            ["under10", "under10", "10to30", "10to30", "30to60", "30to60", "over60"],
        )
        with self.assertRaises(ValueError):
            age_group(-1)

    def test_uniform_starts(self):
        for n in (20, 600, 601, 1801, 3601, 4375):
            for width in (1, 2, 9, 58, n):
                if width > n:
                    continue
                for k in (4, 64, 192):
                    s = spread(n, k)
                    truth = {}
                    for j in range(n - width + 1):
                        age = n - j - width
                        hit = any(j <= t < j + width for t in s)
                        truth.setdefault(age_group(age), []).append(hit)
                        truth.setdefault(None, []).append(hit)
                    for group, values in truth.items():
                        self.assertAlmostEqual(
                            placement(n, k, width, group), sum(values) / len(values)
                        )
        with self.assertRaises(ValueError):
            placement(80, 16, 80, "over60")

    def test_replay_against_online_deletions(self):
        rng = random.Random(1213)
        for k in (5, 16, 64, 192):
            kept = set()
            checkpoints = []
            for n in range(1, 481):
                desired = set(spread(n, k))
                kept.intersection_update(desired)
                if n - 1 in desired:
                    kept.add(n - 1)
                self.assertEqual(kept, desired)
                checkpoints.append(kept.copy())
            for _ in range(85):
                lo = rng.randrange(460)
                hi = min(lo + rng.randrange(1, 50), 480)
                spans = set(range(lo, hi))
                replay = [bool(spans & c) for c in checkpoints[hi - 1 :]]
                item = trace(480, k, lo, hi)
                self.assertEqual(item["at_end_of_event"], replay[0])
                self.assertEqual(item["at_query"], replay[-1])
                self.assertEqual(
                    item["evicted_after_s"],
                    replay.index(False) if replay[0] and not replay[-1] else None,
                )
                self.assertEqual(
                    item["delays"],
                    {str(i): replay[i] for i in DELAYS if i < len(replay)},
                )

    def test_delay_cohort_and_categories(self):
        rows = []
        for i, n in enumerate([900, 2200, 4500]):
            for start in range(0, n, 13):
                end = start + 1
                age = n - end
                states = {str(k): trace(n, k, start, end) for k in (16, 64, 192)}
                rows.append(
                    {
                        "age": age,
                        "trace": states,
                        "group": age_group(age),
                        "key": i,
                        "shown": states["192"]["at_query"] and start % 2 == 0,
                        "correct": start % 3 == 2,
                    }
                )
        d = summarize(rows)
        self.assertEqual(d["joint"]["n"], sum(r["age"] >= 1800 for r in rows))
        self.assertEqual(d["joint"]["videos"], 2)
        for k in ("16", "64", "192"):
            self.assertEqual(sorted(d["joint"][k], reverse=True), d["joint"][k])
        self.assertEqual(sum(d["all"]["stages"].values()), len(rows))
        self.assertEqual(
            sum(d["all"]["correct_by_stage"].values()), sum(r["correct"] for r in rows)
        )
