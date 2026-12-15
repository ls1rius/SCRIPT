import unittest, itertools
import numpy as np
from script.report_twin_repeat import credit, contrast
from script.check_twin_ranks import summarize, ranks


class TestRepeat(unittest.TestCase):
    def test_shared_priority(self):
        for n in range(2, 7):
            for i in range(n):
                a = np.arange(n) % 2
                b = np.zeros(n)
                x = credit(a, i) * credit(b, (i + 1) % n)
                orders = itertools.permutations(range(6))
                ref = [
                    int(
                        next(j for j in p if j < n and a[j] == max(a)) == i
                        and next(j for j in p if j < n) == (i + 1) % n
                    )
                    for p in orders
                ]
                np.testing.assert_array_equal(x, ref)

    def test_shared_stems(self):
        x = credit([0, 0], 0)
        t = contrast(["a", "a", "b", "c"], np.stack([x, x, 1 - x, 1 - x]))
        self.assertEqual(t["net"], 2)
        self.assertEqual(t["sign_p"], 0.25)
        self.assertEqual(t["tie_range"], [2, 2])

    def test_donor(self):
        rng = np.random.default_rng(124)
        rows = []
        for k in ["a", "a", "b", "c", "d", "e"]:
            hit = rng.integers(0, 2, (4, 28))
            pattern = rng.integers(28, size=4)
            rows.append(
                dict(
                    stem=k,
                    hit=hit,
                    pattern=pattern,
                    Pfull=min(hit[j, i] for j, i in enumerate(pattern)),
                    Ufull=min(hit[:, ranks.index((1, 5))]),
                )
            )
        results = summarize(rows)
        for i, r in enumerate(rows):
            donors = [o for o in rows if o["stem"] != r["stem"]]
            avg = np.mean(
                [
                    all(r["hit"][j, v] for j, v in enumerate(o["pattern"]))
                    for o in donors
                ]
            )
            self.assertAlmostEqual(avg, results["borrowed"][i])
            score = [sum(all(o["hit"][:, j]) for o in donors) for j in range(28)]
            self.assertEqual(score.index(max(score)), results["cv"][i])
