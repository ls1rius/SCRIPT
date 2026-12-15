import unittest

import numpy as np

from script.audit_cell_transfer import evaluate, indices
from script.report_cell_capacity import EFFECTS, identities
from script_core.cell_capacity import best, cells, views
from script_core.online_retention import spread


class CellCapacityTest(unittest.TestCase):
    def test_midpoint_and_ties(self):
        t = [(j + 301) / 1000 for j in range(192)]
        anchors = list(range(0, 128, 2))
        grid = cells(t, anchors)
        self.assertEqual(grid[0], [0, 1])
        self.assertEqual(grid[2], [2, 3])
        self.assertEqual(grid[126][-1], 191)
        picked = best(grid, np.zeros(192))
        self.assertEqual(picked, dict(zip(anchors[:16], anchors[:16], strict=True)))
        with self.assertRaises(ValueError):
            cells(t[:-1] + [t[-2] + 0.0001], anchors)

    def test_two_paths(self):
        rng = np.random.default_rng(1234)
        for n in [192, 193, 511, 1024, 4013, 7551]:
            fine = spread(n, 192)
            anchors = spread(n, 64)
            t = np.array(fine) + 0.031
            scores = rng.integers(-4, 5, size=(5, 192))
            archive = {"uids": list("abcde"), "scores": scores.tolist()}
            results, donors = views("video", n, t.tolist(), archive)
            for i, u in enumerate(archive["uids"]):
                z = results[u]
                self.assertNotEqual(u, donors[u])
                self.assertEqual(z["rotated64"], results[donors[u]]["k64"])
                picks = indices(fine, anchors, scores[i])
                for a, ix in picks.items():
                    self.assertEqual(z[a], t[ix].tolist())

    def test_other_donors(self):
        uids = list("abc")
        seq = {u: {"a": np.array([i])} for i, u in enumerate(uids)}
        from script.audit_cell_transfer import ARMS

        lists = {u: dict.fromkeys(ARMS, seq[u]["a"]) for u in uids}
        rows = evaluate(
            "k", uids, np.arange(3), [0], lists, {"a": ("v", 0, 2), "b": ("v", 2, 3)}
        )
        self.assertEqual([r["other"]["winner"] for r in rows], [0.5, 0.5])
        self.assertEqual([r["own"]["winner"] for r in rows], [1, 0])
        self.assertEqual([r["group"] for r in rows], ["common", "added"])
        self.assertEqual(evaluate("k", ["a"], np.arange(3), [0], lists, {}), [])

    def test_decomposition(self):
        from itertools import product

        names = sorted(set().union(*EFFECTS.values()))
        for bits in product([0, 1], repeat=len(names)):
            raw = dict(zip(names, bits, strict=True))
            identities(
                {
                    k: sum(v * raw[a] for a, v in weights.items())
                    for k, weights in EFFECTS.items()
                }
            )
