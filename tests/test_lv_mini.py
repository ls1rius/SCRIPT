import unittest, sys, io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_lv_journal import book
from script_core.lv_mini import *


class MiniTest(unittest.TestCase):
    def test_admit(self):
        grid = set()
        for i in range(9000):
            v = admit(i)
            if v is not None:
                grid.discard(v)
                grid.add(i)
            if i < 420 or i % 31 == 0:
                self.assertEqual(sorted(grid), spread(i + 1, COUNT))

    def test_restore(self):
        rng = np.random.default_rng(9)
        m = Mini("test", book())
        mat = m.matrix()
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 256, (196, 336, 3), np.uint8)).save(buf, "JPEG")
        b = buf.getvalue()
        for i in range(820):
            m.push(
                HEADER.pack(i, len(b)) + b, rng.integers(-127, 128, 768, np.int8), mat
            )
            if i in (1, 384, 775):
                m = Mini.restore(m.encode())
        m.close()
        self.assertLessEqual(len(m.encode()), 2**20)
        m = Mini.restore(m.encode())
        self.assertEqual(m.snapshot()["ms"], 819)
        self.assertIsNone(m.evidence(1))
        self.assertEqual(HEADER.unpack_from(m.evidence(4))[0], 4)
        with self.assertRaises(ValueError):
            m.close()
