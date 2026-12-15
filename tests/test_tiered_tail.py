import unittest

from script_core.recent_key8 import RecentKey8
from script_core.tiered_tail import TieredTail, tiered


class TierTest(unittest.TestCase):
    def test_prefixes(self):
        for levels in [(8, 8, 16), (1, 2, 3, 4), (88,)]:
            old = set()
            for n in range(1, 2100):
                sites = tiered(n, levels)
                self.assertEqual(len(sites), min(n, 192))
                self.assertEqual(sorted(set(sites)), sites)
                self.assertEqual(set(sites) - old, {n - 1})
                old = set(sites)

    def test_dense(self):
        for k in (8, 32):
            for n in (1, 191, 192, 193, 413, 4096):
                self.assertEqual(tiered(n, (k,)), RecentKey8(k).sites(n))

    def test_horizon(self):
        for n in range(4096, 4100):
            a = TieredTail().sites(n)
            self.assertEqual(a[-8:], list(range(n - 8, n)))
            self.assertEqual(a[-16:-8], list(range(0, n - 8, 2))[-8:])
            self.assertEqual(a[-32:-16], list(range(0, a[-16], 4))[-16:])

    def test_invalid(self):
        for levels in [(), (0,), (190, 2)]:
            with self.assertRaises(ValueError):
                tiered(901, levels)

    def test_restore(self):
        import numpy as np

        from script_core.sealed_index import DIM, HEADER

        stream = TieredTail()
        for i in range(960):
            stream.arrive(HEADER.pack(1000 * i + 12, 16) + b"a" * 16, np.ones(DIM))
            if i in [191, 367, 375, 376, 711, 712, 959]:
                saved = stream.dump()
                stream = TieredTail.restore(saved)
                self.assertEqual(stream.dump(), saved)
                self.assertEqual(list(stream.entries), tiered(i + 1))
