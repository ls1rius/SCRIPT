import io, unittest
from PIL import Image
import numpy as np
from test_lv_journal import book
from script_core.lv_luma_gate import Gate, Y, HEADER, JUMP, SIZE


class TestRequest(unittest.TestCase):
    def test_gate(self):
        s = Gate("test", book())
        matrix = s.core.matrix()
        buf = io.BytesIO()
        Image.new("RGB", (336, 196)).save(buf, "JPEG")
        b = buf.getvalue()
        for i in range(1550):
            s.push(HEADER.pack(i * 1001, len(b)) + b, np.ones(768, np.int8), matrix)
            if i == 400:
                s = Gate.restore(s.encode())
        s.close()
        self.assertEqual(len(s.encode()), SIZE)
        s = Gate.restore(s.encode())
        sites = set(s.core.ordinal(j) for j in range(384))
        t = next(
            i
            for i in sites
            if i + 1 not in sites and i + 2 not in sites and i + 2 < 1550
        )
        for j in [t + 1, t + 2]:
            JUMP.pack_into(s.extra, 4 + j * 4, 12 * Y)
        self.assertEqual(s.query(t + 2, "G")[0], t)
        self.assertEqual(s.query(t + 1, "I")[0], t)
        self.assertIsNone(s.lookup(t + 2, "I"))
        self.assertIsNone(s.lookup(t + 1, "A"))
        self.assertEqual(s.lookup(t + 1, "J")[0], t)
        JUMP.pack_into(s.extra, 4 + (t + 1) * 4, 24 * Y)
        self.assertIsNone(s.lookup(t + 1, "G"))
        self.assertEqual(s.query(t + 1, "U")[0], t)
        self.assertEqual(s.query(t, "I")[1], s.query(t + 1, "U")[1])
        with self.assertRaises(LookupError):
            s.lookup(1550, "G")
        with self.assertRaises(ValueError):
            Gate.restore(s.encode()[:-1])
