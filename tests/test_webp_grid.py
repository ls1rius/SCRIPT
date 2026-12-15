import io
import unittest

import numpy as np
from PIL import Image

from script_core.double_grid import HEADER, ROOM
from script_core.packet_key8 import quantize
from script_core.webp_grid import WebGrid


class TestWebGrid(unittest.TestCase):
    def test_records(self):
        x = WebGrid()

        def key(img):
            return np.array(img, dtype=np.float32).reshape(-1)[:768] + 1

        for i, rgb in enumerate(
            [
                Image.new("RGB", (336, 196), "blue"),
                Image.fromarray(
                    np.random.default_rng(4).integers(
                        0, 256, (196, 336, 3), dtype=np.uint8
                    )
                ),
            ]
        ):
            f = io.BytesIO()
            rgb.save(f, "JPEG", quality=15)
            packet = HEADER.pack(i * 1000, f.tell()) + f.getvalue()
            self.assertTrue(x.push(packet, key))
            y = WebGrid.restore(x.storage)
            self.assertEqual(y.image(i).size, (336, 196))
            self.assertEqual(len(y.storage), 1048324)
            pos = 4 + 2730 * i
            self.assertLessEqual(HEADER.unpack_from(y.storage, pos)[1] + 8, ROOM)
            f.seek(0)
            orig = quantize(key(Image.open(f).convert("RGB"))).tobytes()
            self.assertEqual(y.storage[pos + ROOM : pos + 2730], orig)
        self.assertEqual(y.times(), [0, 1])

    def test_reject_non_webp(self):
        x = WebGrid()
        buf = io.BytesIO()
        Image.new("RGB", (336, 196), "red").save(buf, "JPEG")
        x.push(HEADER.pack(0, buf.tell()) + buf.getvalue(), lambda img: np.ones(768))
        x.storage[12] = 0
        with self.assertRaises(ValueError):
            WebGrid.restore(x.storage)
