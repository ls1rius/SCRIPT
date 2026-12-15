"""Prefix equivalence with full readers, including partial final windows and ties."""

import unittest, random
from test_twin_small import new
from script_core.twin_small import YUV, Small
from script_core.twin_phase import Phase
from script_core.twin_edge import Edge


class Equivalence(unittest.TestCase):
    def test_all_prefixes(self):
        for mode, step in [("P", 4), ("D", 4), ("P", 2)]:
            rng = random.Random(123)
            small = new(mode, step)
            full = Edge(mode) if step == 4 else Phase(mode)
            sign = 0
            for n in range(93):
                sign ^= (1 << rng.choice([0, 0, 1, 3, 7, 30, 300, 300, 301])) - 1
                key = sign.to_bytes(96, "big")
                image = bytes([n]) * YUV
                small.push(n, image, key, n % 12)
                full.push(n, image, key)
                a = Small.restore(small.data)
                b = (
                    Edge.restore(full.data)
                    if step == 4
                    else Phase.restore(full.encode())
                )
                a.close()
                b.close()
                ranked = sorted(b.read(), key=lambda pair: (-pair[0][2], pair[0][3]))[
                    :2
                ]
                self.assertEqual(a.read(), sorted(ranked))
