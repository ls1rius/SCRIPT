import unittest, random
from script_core.twin_edge import Edge, ARMS, YUV, SIZE, start


class TestEdge(unittest.TestCase):
    def test_prefix_recovery(self):
        rng = random.Random(3)
        keys = [rng.randrange(8) for i in range(57)]
        for p in ARMS:
            e = Edge(p)
            for i, k in enumerate(keys):
                e.push(i / 4, bytes([i]) * YUV, k.to_bytes(96, "little"))
                e = Edge.restore(e.data)
                f = Edge.restore(e.data)
                f.close()
                self.assertEqual(len(f.data), SIZE)
                self.assertFalse(any(f.data[start(8) :]))
                winners = [
                    max(
                        range(j, min(j + 4, i)),
                        key=lambda b: (keys[b] ^ keys[b + 1]).bit_count(),
                    )
                    for j in range(0, i, 4)
                ]
                best = sorted(
                    winners, key=lambda b: -(keys[b] ^ keys[b + 1]).bit_count()
                )[:8]
                self.assertEqual(len(f.read()), len(best))
                for (info, buf), b in zip(f.read(), sorted(best)):
                    u = {"P": b, "D": b + 1, "F": b // 4 * 4}[p]
                    self.assertEqual(
                        info, (u, u / 4, (keys[b] ^ keys[b + 1]).bit_count(), b)
                    )
                    self.assertTrue(buf == bytes([u]) * YUV)

    def test_closed(self):
        e = Edge("P")
        with self.assertRaises(ValueError):
            e.read()
        e.push(1, bytes(YUV), bytes(96))
        with self.assertRaises(ValueError):
            e.push(1, bytes(YUV), bytes(96))
        e.close()
        with self.assertRaises(ValueError):
            e.push(2, bytes(YUV), bytes(96))
        self.assertEqual(e.read(), [])
