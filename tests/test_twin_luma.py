import unittest
from script_core.twin_luma import Signal, MODES, YUV, Y, unpack, SIZE


class TestLuma(unittest.TestCase):
    def test_stream(self):
        for mode in MODES:
            w = Signal(mode)
            scores = []
            for i in range(56):
                val = i**2 % 256
                key = 2 ** (i**3 % 512) - 1
                if i:
                    scores.append(
                        dict(L=abs(val - old) * Y, C=(key ^ last).bit_count())
                    )
                old, last = val, key
                w.push(
                    float(i),
                    bytes([val]) * YUV,
                    None if mode == "LL" else key.to_bytes(96, "little"),
                )
                if i in (0, 1, 6, 31, 32, 37):
                    w = Signal.restore(w.data)
            w.close()
            w = Signal.restore(w.data)
            self.assertEqual(len(w.data), SIZE)
            blocks = [
                range(i, min(i + 4, len(scores))) for i in range(0, len(scores), 4)
            ]
            top = sorted(blocks, key=lambda b: -max(scores[j][mode[0]] for j in b))[:8]
            expected = sorted(max(b, key=lambda j: scores[j][mode[1]]) for b in top)
            for (row, buf), idx in zip(w.read(), expected, strict=True):
                i, t, peak, best = unpack(row)
                self.assertEqual((i, t, best), (idx, float(idx), scores[idx][mode[1]]))
                self.assertEqual(buf, bytes([idx**2 % 256]) * YUV)
                self.assertEqual(peak, max(scores[j][mode[0]] for j in blocks[i // 4]))
            with self.assertRaises(ValueError):
                w.push(56.0, bytes(YUV), bytes(96))

    def test_ties(self):
        s = Signal("LL")
        with self.assertRaises(ValueError):
            s.push(0, bytes(YUV), bytes(96))
        for i in range(42):
            s.push(i, bytes(YUV))
        s.close()
        self.assertEqual([v[0][0] for v in s.read()], list(range(0, 32, 4)))
