import io, unittest
from PIL import Image
import numpy as np
from test_lv_journal import book
from script_core.lv_h4 import H4, H4Large, Mini, HEADER
from script.report_lv_keybits import transcode


class TestH4(unittest.TestCase):
    def test_restore(self):
        rng = np.random.default_rng(59)
        m, h, l = [c("t", book()) for c in (Mini, H4, H4Large)]
        matrix = m.matrix()
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 256, (196, 336, 3), np.uint8)).save(buf, "JPEG")
        b = buf.getvalue()
        for i in range(512):
            x = rng.integers(-127, 128, 768, dtype=np.int8)
            data = HEADER.pack(i, len(b)) + b
            q = m.push(data, x, matrix)
            self.assertEqual(h.push(data, x, matrix), q)
            q2 = l.push(data, x, matrix)
            if q is not None:
                self.assertGreaterEqual(q2, q)
            if i in [1, 384, 457]:
                h = H4.restore(h.encode())
                l = H4Large.restore(l.encode())
        for state in (m, h, l):
            state.close()
        self.assertEqual(h.encode(), transcode(m.encode(), "H"))
        self.assertEqual(h.size, 900885)
        self.assertEqual(l.size, 1048341)
        self.assertEqual(l.log[4:], h.log[4:])
        for i in range(384):
            self.assertEqual(l.ordinal(i), h.ordinal(i))
            self.assertEqual(l.slot(i)[-384:], h.slot(i)[-384:])
        with self.assertRaises(ValueError):
            H4.restore(l.encode())
