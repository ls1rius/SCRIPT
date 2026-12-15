import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from script_core.equal_bytes import LIMIT, SMALL
from script_core.long_memory import COUNT, encode
from script_core.online_retention import spread
from script_core.packet_key8 import ROOM, Key8, build_end, quantize
from script_core.packet_stream import COUNTER
from script_core.sealed_index import DIM, HEADER


class TestKey8(unittest.TestCase):
    def test_scale_and_invalid(self):
        x = np.random.default_rng(42).normal(size=DIM)
        np.testing.assert_array_equal(quantize(x), quantize(2 * x))
        self.assertEqual(quantize(x).dtype, np.int8)
        for bad in [np.zeros(DIM), x[1:], np.full(DIM, np.nan)]:
            self.assertRaises(ValueError, quantize, bad)

    def test_replay_and_corrupt_key(self):
        def visual(im):
            return np.arange(DIM, dtype=float) - im.getpixel((0, 0))[0]

        x = Key8()
        all_packets = []
        self.assertRaises(ValueError, x.matrix)
        for i in range(245):
            p = encode(Image.new("RGB", (336, 196), (i, 0, 5)), i * 1000)
            all_packets.append(p)
            taken = x.push(p[: 8 + HEADER.unpack_from(p)[1]], visual)
            self.assertEqual(taken, i in spread(i + 1, COUNT))
            if i in (63, 193):
                x = Key8.restore(bytes(x.storage))
        self.assertLessEqual(len(x.storage), LIMIT)
        self.assertEqual(len(x.storage), 4 + SMALL * COUNT)
        self.assertEqual(x.times(), spread(245, COUNT))
        self.assertEqual(x.matrix().shape, (192, DIM))
        np.testing.assert_array_equal(x.matrix()[6], quantize(visual(x.image(6))))
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "orig.bin"
            src.write_bytes(
                COUNTER.pack(245) + b"".join(all_packets[i] for i in spread(245, COUNT))
            )
            y = build_end(src, visual)
            self.assertEqual(y.storage, x.storage)
        x.storage[4 + ROOM : 4 + SMALL] = bytes(DIM)
        self.assertRaises(ValueError, Key8.restore, x.storage)
