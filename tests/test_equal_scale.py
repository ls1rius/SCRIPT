import unittest

from script.report_equal_scale import ARMS, summarize, validate
from script.run_equal_scale import align


class EqualScaleTest(unittest.TestCase):
    def test_selection_and_donor(self):
        xs = list(range(16))
        ys = list(range(48, 64))
        group = {}
        qs = {}
        for u, x, y in (("a", xs, ys), ("b", ys, xs)):
            group[u] = {"prompt": u, "views": {"clip": x, "rot_clip": y}}
            qs[u] = {"prompt": u, "views": {"mid": x, "donor64": y}}
        ts = list(range(64))
        scores = {"times": ts, "scores": [ts, ts[::-1]], "uids": ["b", "a"]}
        self.assertEqual(
            align("k", qs, group, scores)["b"]["views"]["donor_compact"], xs
        )
        group["a"]["views"]["rot_clip"] = xs
        with self.assertRaises(AssertionError):
            align("k", qs, group, scores)
        group["a"]["views"]["rot_clip"] = ys
        scores["uids"].reverse()
        with self.assertRaises(AssertionError):
            align("k", qs, group, scores)

    def test_projection_and_order(self):
        times = list(range(16))
        z = {
            "image_tokens": 1344,
            "raw": [-2.0, -2.0, -4.0, -3.0],
            "original": [8, 8, 6, 7],
            "roundtrip": [8, 8, 6, 7],
            "projected": [8.01, 8.02, 6.0, 7.0],
            "presentation": times,
        }
        validate({"a": z}, {"views": {"a": times}})
        with self.assertRaises(AssertionError):
            validate({"a": z}, {"views": {"a": times[::-1]}})
        z["raw"][0] = -1.9
        with self.assertRaises(AssertionError):
            validate({"a": z}, {"views": {"a": times}})

    def test_matching_requires_specificity(self):
        rows = [
            {
                "key": str(i),
                "ok": {a: int(a in ["compact", "donor_compact"]) for a in ARMS},
            }
            for i in range(10)
        ]
        result = summarize(rows, False)
        self.assertTrue(result["passed"])
        self.assertFalse(result["both"])
        for row in rows:
            row["ok"]["donor_compact"] = 0
        self.assertTrue(summarize(rows, False)["both"])
