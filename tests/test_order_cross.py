import unittest

import numpy as np

from script_core.order_cross import presentations, score, video_interval


class TestCross(unittest.TestCase):
    def test_design(self):
        uids = ["q", "r", "s"]
        values = {
            "uids": uids,
            "scores": [list(range(192)), list(range(192))[::-1], [0] * 192],
        }
        matched = {
            "q": list(range(176, 192)),
            "r": list(range(16)),
            "s": list(range(16)),
        }
        out = presentations("k", 192, list(range(192)), values, matched)
        self.assertCountEqual(
            [x["presentation"]["rotated"] for x in out.values()], list(matched.values())
        )
        for uid, q in out.items():
            self.assertNotEqual(uid, q["rotation"])
            for a in ["small", "rotated"]:
                v = q["presentation"][a]
                z = q["presentation"][a + "_rev"]
                self.assertEqual([v[0], v[-1], *v[1:-1]], [z[0], z[-1], *z[-2:0:-1]])
                self.assertEqual(q["selections"][a + "_rev"], v)
        with self.assertRaises(ValueError):
            presentations(
                "k", 192, list(range(192)), values, {**matched, "s": list(range(1, 17))}
            )

    def test_score(self):
        self.assertEqual(score([2, 2, 1, 0], "B"), score([3, 3, 2, 1], "B"))
        self.assertEqual(score([2, 2, 1, 0], "B")["pred"], "A")
        self.assertEqual(score([2, 2, 1, 0], "B")["ties"], 2)
        self.assertEqual(score([2, 2, 1, 0], "B")["gap"], 0)
        self.assertAlmostEqual(score([0] * 4, "A")["logp"], -np.log(4))

    def test_weights(self):
        s = video_interval(["x", "x", "y"], [1, 1, -1])
        self.assertEqual(s["ci"], [-1, 1])
        self.assertAlmostEqual(s["mean"], 1 / 3)
        self.assertEqual(s["per_video_sum"], {"x": 2, "y": -1})
