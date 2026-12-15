import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from test_lv_journal import packet, book
from script_core.lv_local import Local, Journal, SIZE, ARMS, choose, spread, COUNT


class LocalTest(unittest.TestCase):
    def test_labels_and_pixels(self):
        x = Journal("same", book())
        m = x.matrix()
        states = [Local("same", book(), a) for a in ARMS]
        for i in range(1811):
            p = packet(i, i % 10, i // 7 % 3)
            x.push(p, m)
            for s in states:
                s.push(p, m)
            if i in (0, 6, 7, 8, 1214, 1222, 1727):
                states = [Local.restore(s.encode()) for s in states]
                self.assertEqual(len(set(s.images.header[2:] for s in states)), 1)
                if i < 7:
                    self.assertIsNone(states[0].evidence(0))
        x.close()
        for s in states:
            s.close()
            self.assertEqual(len(s.encode()), SIZE)
            s = Local.restore(s.encode())
            self.assertTrue(np.array_equal(s.records(), x.records()))
            self.assertEqual(
                sorted(s.images.info(j)[1] for j in range(COUNT)), spread(227, COUNT)
            )
            with self.assertRaises(ValueError):
                s.push(packet(1811), m)
        for i in range(1811):
            self.assertTrue(x.evidence(i) == states[0].evidence(i))

    def test_directions(self):
        rows = [
            ((1, 1, 1, label, 1), new, support)
            for label, new, support in [(1, 0, 0), (2, 0, 2), (2, 2, 1), (1, 2, 2)]
        ]
        keys = [0, 1, 1, 15]
        self.assertEqual([choose(a, rows, keys) for a in ARMS], [0, 1, 1, 2, 3, 1, 3])
        self.assertEqual([choose(a, rows[:1], keys[:1]) for a in ARMS], [0] * 7)
