import unittest

import numpy as np
from PIL import Image

from script_core.compact_reader import read_compact
from script_core.long_memory import COUNT, encode
from script_core.online_retention import spread
from script_core.packed_stream import PackedStream
from script_core.packet_key8 import Key8
from script_core.sealed_index import HEADER


class TestCompactReader(unittest.TestCase):
    def test_on_demand(self):
        def visual(images):
            self.assertEqual(len(images), 4)
            return np.tile(np.arange(768, dtype=np.float32), (4, 1))

        def score(stem, matrix):
            self.assertEqual(stem, "where?")
            self.assertEqual(matrix.shape, (192, 768))
            return np.arange(192)

        a = PackedStream()
        b = Key8()
        self.assertRaises(ValueError, read_compact, a, "where?", score)
        image = Image.new("RGB", (336, 196), "green")
        for i in range(193):
            data = encode(image, i * 1000)
            p = (
                data[: 8 + HEADER.unpack_from(data)[1]]
                if i in spread(i + 1, COUNT)
                else None
            )
            a.push(p, visual)
            b.push(p, lambda im: np.arange(768))
        self.assertEqual(len(a.pending), 1)
        checkpoint = a.dump()
        timed, cost = read_compact(a, "at 03:12?", None)
        self.assertEqual(cost, 0)
        self.assertEqual(a.dump(), checkpoint)
        self.assertEqual(timed[-1][0], 192)
        self.assertRaises(ValueError, read_compact, a, "where?", score)
        pairs, cost = read_compact(a, "where?", score, encode=visual)
        self.assertEqual(cost, 4)
        self.assertEqual(len(a.pending), 0)
        self.assertEqual(len(pairs), 16)
        for bank in (a, b):
            other, cost = read_compact(bank, "where?", score)
            self.assertEqual(cost, 0)
            self.assertEqual(
                [(t, im.tobytes()) for t, im in other],
                [(t, im.tobytes()) for t, im in timed],
            )
            self.assertRaises(
                ValueError, read_compact, bank, "where?", lambda *_: np.zeros(17)
            )
