import unittest

import numpy as np
from PIL import Image

from script_core.equal_bytes import LIMIT
from script_core.long_memory import COUNT, encode
from script_core.online_retention import spread
from script_core.packed_stream import MAXIMUM, PackedStream
from script_core.sealed_index import DIM, HEADER


def packet(i):
    data = encode(Image.new("RGB", (336, 196), (i % 256, 8, 37)), i * 1000)
    return data[: 8 + HEADER.unpack_from(data)[1]]


def dummy(images):
    return np.stack(
        [np.arange(DIM, dtype=np.float32) + 1 + x.getpixel((0, 0))[0] for x in images]
    )


class TestPackedStream(unittest.TestCase):
    def test_restore_flush(self):
        a, b = PackedStream(), PackedStream()
        total = actual = dropped = peak = 0
        for n in range(1, 741):
            p = packet(n) if n - 1 in spread(n, COUNT) else None
            now, lost = a.push(p, dummy, eager=True)
            self.assertEqual(lost, 0)
            total += now
            written, lost = b.push(p, dummy)
            actual += written
            dropped += lost
            peak = max(b.size, peak)
            if b.pending:
                self.assertRaises(ValueError, b.matrix)
            if n in (3, 192, 300, 600, 740):
                data = b.dump()
                b = PackedStream.restore(data)
                self.assertEqual(data, b.dump())
                if n >= COUNT:
                    actual += b.flush(dummy)
                    self.assertEqual(a.dump(), b.dump())
                    np.testing.assert_array_equal(a.matrix(), b.matrix())
        self.assertEqual(total, actual + dropped)
        self.assertEqual(peak, MAXIMUM)
        self.assertLessEqual(peak, LIMIT)

    def test_invalid(self):
        x = PackedStream()
        self.assertRaises(ValueError, x.push, None, dummy)
        self.assertRaises(ValueError, x.flush, dummy)
        p = packet(1)
        x.push(p, dummy)
        self.assertRaises(ValueError, x.push, p, dummy)
        data = x.dump()
        for v in [
            data[:-1],
            data + b"0",
            data[:8] + b"\x02" + data[9:],
            data[:-1] + b"1",
        ]:
            self.assertRaises(ValueError, PackedStream.restore, v)
