import unittest
from script_core.twin_local import Local, YUV, MODES, SIZE


class CheckLocal(unittest.TestCase):
    def test_recovery(self):
        for mode in MODES:
            x = Local(mode)
            trace = []
            for i, v in enumerate([0] * 5 + [20] * 4 + [45] * 61):
                w = x.push(i / 4, bytes([v]) * YUV)
                if w is not None:
                    trace.append(w)
                x = Local.restore(x.data)
            trace.append(x.close())
            self.assertEqual(trace, [dict(G=8, L=4, F=0)[mode], 16, 32, 48, 64])
            self.assertEqual(len(x.data), SIZE)
            self.assertEqual(
                sorted(Local.restore(x.data).info(j)[0] for j in (0, 2, 4)),
                [trace[0], 16, 64],
            )
            with self.assertRaises(ValueError):
                x.close()
