import unittest
from script_core.twin_linked import Linked, YUV, SIZE


class Check(unittest.TestCase):
    def test_stream(self):
        for vals in (
            [0] * 18,
            [1, 1, 1, 1, 50, 120, 120, 120, 120, 100, 110, 109, 115, 240],
        ):
            x = Linked()
            for i, v in enumerate(vals):
                x.push(i / 4, bytes([v]) * YUV)
                x = Linked.restore(x.data)
            x.close()
            self.assertEqual(len(x.data), SIZE)
            x = Linked.restore(x.data)
            scores = [abs(a - b) for a, b in zip(vals, vals[1:])]
            peaks = [
                max(range(i, min(i + 4, len(scores))), key=scores.__getitem__)
                for i in range(0, len(scores), 4)
            ]
            p, q = sorted(peaks, key=lambda i: -scores[i])[:2]
            for a, pair in zip(
                ["A", "B", "X", "Y"], [(p, p + 1), (q, q + 1), (p, q + 1), (q, p + 1)]
            ):
                self.assertEqual(
                    [(r[0], b[0]) for r, b in x.read(a)],
                    [(i, vals[i]) for i in sorted(pair)],
                )
            with self.assertRaises(ValueError):
                x.push(20, bytes(YUV))
