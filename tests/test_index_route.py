"""Synthetic checks for clock routing, donor reuse and clustered inference."""

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from script.check_index_route import independent, packets
from script.report_index_route import comparisons, stat
from script.run_index_route import route, sources


class IndexRouteTests(unittest.TestCase):
    def test_stamp_and_nearest(self):
        ts = list(range(64))
        sem = ts[-16:]
        for stem in ("at 00:32?", "from 00:27-00:37", "00:27 00:41 00:37"):
            flagged, x = route(stem, ts, sem)
            self.assertTrue(flagged)
            self.assertEqual(x, ts[24:40])
            self.assertEqual((sem, x), independent(stem, ts, ts))
        self.assertEqual(route("no clock", ts, sem), (False, sem))
        self.assertEqual(route("what at 10:00", ts, sem), (True, sem))
        with self.assertRaises(ValueError):
            route("(A) 10:34", ts, sem)
        with self.assertRaises(ValueError):
            route("what?", ts, sem[::-1])

    def test_two_directions(self):
        group = ["a", "b", "c", "d", "e"]
        x = sources("video", group)
        self.assertEqual(x, sources("video", group[::-1]))
        for u in group:
            self.assertEqual(len({a[u] for a in x.values()}), 3)
            self.assertEqual(x["F"][x["B"][u]], u)
        with self.assertRaises(ValueError):
            sources("v", group[:2])

    def test_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bank"
            p.write_bytes(struct.pack("<III", 1, 2003, 2) + b"xy" + bytes(6))
            z = packets(p, 1, 16)
            self.assertEqual(z[2.003][-2:], b"xy")
            p.write_bytes(struct.pack("<III", 1, 2003, 9) + bytes(8))
            with self.assertRaises(AssertionError):
                packets(p, 1, 16)

    def test_cluster(self):
        keys = np.array(["a", "a", "b", "c", "d"])
        x = {p: {t: np.zeros((5, 25), int) for t in "HSK"} for p in "NFB"}
        x["N"]["K"][0, :12] = 1
        x["F"]["H"][0, :] = 1
        x["B"]["K"][1, :] = 1
        y = {t: np.zeros((5, 25), int) for t in "HSK"}
        v = comparisons(keys, x, y)
        self.assertEqual(v["KH"]["mean_rule"]["net"], 0.5)
        self.assertEqual(v["KH"]["projection"]["net"], 0)
        self.assertEqual(v["KH"]["bf16"]["pp"], 20)
        self.assertEqual(v["KH_match"]["mean_rule"]["net"], 0.5)
        self.assertEqual(v["KS_match"]["mean_rule"]["net"], 0)
        self.assertEqual(v["KS_match"]["mean_rule"]["p"], 1)
        self.assertEqual(v["K_route"], v["KH"])
        self.assertEqual(v["KH"], comparisons(keys, {"N": x["N"]}, y)["KH"])
        with self.assertRaises(ValueError):
            stat(keys, np.zeros((5, 24)))


if __name__ == "__main__":
    unittest.main()
