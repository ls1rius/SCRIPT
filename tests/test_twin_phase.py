import unittest
from script_core.twin_phase import Phase, YUV, SIZE


class PhaseTest(unittest.TestCase):
    def test_roundtrip(self):
        for n in (0, 1, 2, 16, 17, 18, 51):
            states = [Phase(a) for a in "PTR"]
            for i in range(n):
                for s in states:
                    s.push(i / 2, bytes([i]) * YUV, bytes([i]) * 96)
                self.assertEqual(len({s.header for s in states}), 1)
                states = [Phase.restore(s.encode()) for s in states]
            for s in states:
                s.close()
                self.assertEqual(len(s.encode()), SIZE)
                rows = Phase.restore(s.encode()).read()
                self.assertEqual(len(rows), min(n // 2, 8))
                for (i, t, score, src), b in rows:
                    self.assertEqual(
                        (i, t, score, b[0]),
                        (src, src / 2, (src ^ (src + 1)).bit_count() * 96, src),
                    )
                with self.assertRaises(ValueError):
                    s.close()
