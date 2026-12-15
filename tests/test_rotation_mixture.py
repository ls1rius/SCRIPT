import unittest
from collections import Counter
from itertools import product

from script.audit_rotation_mixture import NAMES, calc, category, mixture, recover


class TestMixture(unittest.TestCase):
    def test_convolution(self):
        groups = [(1, -1), (-2, 5), (2, 4), (0, 0)]
        observed = mixture(groups)
        hist = Counter(map(sum, product(*groups)))
        self.assertEqual(observed["hist"], hist)
        self.assertEqual(
            observed["positive"], sum(v for k, v in hist.items() if k > 0) / 16
        )
        self.assertEqual(observed["observed"], 1)
        self.assertEqual(observed["all_backward"], 8)
        with self.assertRaises(ValueError):
            mixture([[0, 1, 2]])

    def test_cycle(self):
        step = {"a": "b", "b": "c", "c": "a"}
        x, y = recover({"a": 3, "b": 1, "c": 2}, step)
        self.assertEqual(x, {"a": 1, "b": 2, "c": 3})
        self.assertEqual(y, {"a": 2, "b": 3, "c": 1})

    def test_symmetric(self):
        a = {t: 0 for group in NAMES for t in group}
        b = dict(a, compact=1, donor64=1, inv_compact=1)
        c = dict(a, inv_mid=1)
        videos = {"k": {"a": a, "b": b, "c": c}}
        scores = {u: {"key": "k", "value": z} for u, z in videos["k"].items()}
        r = calc(videos, scores)
        dist = r["allocation"]["interaction"]
        self.assertEqual(dist["observed"], 2)
        self.assertEqual(dist["all_backward"], 1)
        self.assertEqual(sum(e["interaction"] for e in r["edges"]), 1.5)
        self.assertTrue(
            all(int(e["change"]) == 2 * e["interaction"] for e in r["edges"])
        )
        self.assertEqual(category([None] + [0] * 7), ("unknown", "missing"))
        self.assertEqual(category([1] * 8), ("all", "0"))
        self.assertEqual(category([0] * 8), ("none", "0"))
