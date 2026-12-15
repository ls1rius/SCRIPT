import unittest

from script.report_inverse_donor import analyze
from script.report_inverse_small import ARMS, differences


class TestInverseSmall(unittest.TestCase):
    def test_pair_before_clustering(self):
        def row(k, **kwargs):
            return {
                "key": k,
                "uid": k + "uid",
                "ok": dict(dict.fromkeys(ARMS, 0), **kwargs),
                "fp": dict.fromkeys(ARMS, 0),
            }

        a = [row("a", mid=1), row("b")]
        b = [row("b", donor64=1), row("a", compact=1, inv_mid=1)]
        d = differences(a, b)
        self.assertEqual(d[0]["ok"]["mid"], -1)
        self.assertEqual(d[0]["ok"]["compact"], 1)
        z = analyze(["a", "b"], d, "ok")
        self.assertEqual(z["average_interaction"]["net"], 3)
        self.assertEqual(z["direct"]["net"], 2)
        self.assertEqual(z["inverse"]["net"], -1)
        self.assertEqual(z["forward"]["net"], -1)
        self.assertEqual(analyze(["a", "b"], d, "fp")["average_interaction"]["net"], 0)
        b[0]["key"] = "d"
        with self.assertRaises(AssertionError):
            differences(a, b)
