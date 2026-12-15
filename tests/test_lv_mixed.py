import unittest, io
from PIL import Image
from script_core.lv_mixed import (
    Mixed,
    COUNT,
    FULL,
    BOOK,
    SIZE,
    HEADER,
    spread,
    thumbnail,
    LARGE,
)
import numpy as np


class TestMixed(unittest.TestCase):
    def test_prefix(self):
        s = Mixed("test", bytes(BOOK))
        buf = io.BytesIO()
        Image.new("RGB", (336, 196), (32, 45, 230)).save(buf, "JPEG")
        blob = buf.getvalue()
        key = np.ones(768, dtype=np.int8)
        mat = np.ones((64, 768), dtype=np.float32)
        images = {}
        self.assertLessEqual(SIZE, 2**20)
        for i in range(800):
            packet = HEADER.pack(1000 * i, len(blob)) + blob
            images[i] = packet
            s.push(packet, key, mat)
            n = i + 1
            if n in (1, 151, 152, 153, 177, 178, 301, 631):
                s = Mixed.restore(s.encode())
            for k in (FULL, COUNT):
                self.assertEqual(
                    sorted(s.ordinal(j) for j in range(min(n, k))), spread(n, k)
                )
        s.close()
        s = Mixed.restore(s.encode())
        self.assertGreater(s.info[3], 0)
        for j in range(COUNT):
            i = s.ordinal(j)
            expected = (
                images[i].ljust(LARGE, b"\0") if j < FULL else thumbnail(images[i])[0]
            )
            self.assertEqual(s.evidence(i), expected + key.tobytes())
        with self.assertRaises(ValueError):
            s.push(packet, key, mat)
        with self.assertRaises(ValueError):
            Mixed.restore(s.encode()[:-1])
