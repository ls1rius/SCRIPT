import unittest, random
from script_core.twin_victim import Matched, ARMS, dispersed, random_victim, SIZE
from script_core.twin_edge import Edge, YUV


class Victim(unittest.TestCase):
    def test_prefix(self):
        rng = random.Random(11)
        stores = [Matched(a) for a in ARMS]
        ref = Edge("P")
        for i in range(135):
            key = (rng.getrandbits(32) if i >= 48 else 3).to_bytes(96, "big")
            payload = bytes([i]) * YUV
            ref.push(i, payload, key)
            for s in stores:
                s.push(i, payload, key)
            self.assertTrue(ref.data == stores[0].data)
            self.assertTrue(all(s.header == ref.header for s in stores))
            if i % 13 == 0:
                stores = [Matched.restore(s.encode()) for s in stores]
        ref.close()
        for s in stores:
            s.close()
            self.assertEqual(s.header, ref.header)
            self.assertEqual(len(s.encode()), SIZE)
            for (k, t, _, _), image in s.read():
                self.assertTrue(image == bytes([k]) * YUV)

    def test_ties(self):
        self.assertEqual(dispersed([0, 1, 2, 3, 4, 5, 6, 7], 8), 0)
        sites = [1, 2, 3, 4, 5, 6, 7, 8]
        self.assertEqual(dispersed(sites, 9), 7)
        self.assertEqual(random_victim(31, sites), 7 - random_victim(31, sites[::-1]))
