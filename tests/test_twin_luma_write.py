import unittest
from script_core.twin_luma_write import Point, Signal, YUV, unpack


class TestPoint(unittest.TestCase):
    def test_blocks(self):
        for n in [1, 2, 4, 5, 37, 46, 51, 72]:
            p = Signal("LL")
            x = [Point(a) for a in "DF"]
            for i in range(n):
                b = bytes([i * i % 251 if i < 48 else 100]) * YUV
                p.push(i, b)
                for j, s in enumerate(x):
                    s.push(i, b)
                    if i % 7 == 4:
                        x[j] = Point.restore(s.data)
            p.close()
            for s in x:
                s.close()
                s = Point.restore(s.data)
                self.assertEqual(p.header[1:5], s.header[1:5])
                self.assertEqual(s.header[5], p.header[5 if s.mode == "D" else 3])
                for (v, _), (z, buf) in zip(p.read(), s.read(), strict=True):
                    k = v[0] + 1 if s.mode == "D" else v[0] // 4 * 4
                    self.assertEqual(z, (k, float(k), v[0] % 4, v[3]))
                    self.assertEqual(buf, bytes([k * k % 251 if k < 48 else 100]) * YUV)
                with self.assertRaises(ValueError):
                    s.push(n, bytes(YUV))
