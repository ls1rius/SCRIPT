import unittest, io
from PIL import Image
import numpy as np
from test_lv_journal import book
from script_core.lv_h460 import Wide, H4, HEADER, admit, spread, COUNT


class TestWide(unittest.TestCase):
    def test_all(self):
        actual = set()
        for i in range(9000):
            old = admit(i)
            if old is not None:
                if i >= COUNT:
                    actual.remove(old)
                actual.add(i)
            self.assertEqual(actual, set(spread(i + 1, COUNT)))
            self.assertTrue(set(spread(i + 1, 384)) <= actual)

    def test_restore(self):
        w = Wide("t", book())
        self.assertEqual(w.size, 1047945)
        self.assertGreater(w.size + w.stride, 2**20)
        matrix = w.matrix()
        buf = io.BytesIO()
        Image.new("RGB", (336, 196)).save(buf, "JPEG")
        b = buf.getvalue()
        for i in range(939):
            w.push(HEADER.pack(i, len(b)) + b, np.ones(768, np.int8), matrix)
            if i in [0, 459, 460, 915]:
                w = Wide.restore(w.encode())
        w.close()
        w = Wide.restore(w.encode())
        self.assertEqual([i for i in range(939) if w.evidence(i)], spread(939, 460))
        with self.assertRaises(ValueError):
            H4.restore(w.encode())
