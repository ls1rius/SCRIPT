"""Verify overlap, ordering and leftover batches without invoking CLIP."""

import io, struct, unittest
import numpy as np
from PIL import Image
from script.cache_lv_continuous import fill, admit, HEADER
from script_core.long_memory import WIDTH, HEIGHT
from script_core.lv_edge import Store, ROOM, SIZE, COUNT


def packet(i):
    stream = io.BytesIO()
    Image.new("RGB", (WIDTH, HEIGHT), (i % 255,) * 3).save(stream, format="JPEG")
    jpeg = stream.getvalue()
    return HEADER.pack(i * 1000, len(jpeg)) + jpeg


def mock_tape(n):
    buf = io.BytesIO()
    for i in range(n):
        p = packet(i)
        buf.write(struct.pack("<I", len(p)) + p)
    buf.seek(0)
    return buf


class TestContinuous(unittest.TestCase):
    def test_nonoverlap(self):
        n = 401
        ids = np.array([i for i in range(n) if admit(i)])
        base = np.full((len(ids), 768), 127, np.int8)
        calls = []

        def encode(images):
            calls.append(len(images))
            return np.full((len(images), 768), -127, np.int8)

        ts, k, m = fill(mock_tape(n), (ids, ids * 1000, base), n, encode)
        self.assertEqual(sum(calls), m)
        self.assertEqual(m, n - len(ids))
        self.assertEqual(max(calls), 32)
        self.assertLess(calls[-1], 32)
        np.testing.assert_array_equal(ts, np.arange(n) * 1000)
        np.testing.assert_array_equal(
            k[:, 0], [127 if admit(i) else -127 for i in range(n)]
        )

    def test_missing_and_invalid(self):
        base = (np.arange(2), np.arange(2) * 1000, np.full((2, 768), 127, np.int8))
        with self.assertRaises(AssertionError):
            fill(mock_tape(1), base, 2, None)
        with self.assertRaises(ValueError):
            fill(io.BytesIO(bytes(4)), base, 1, None)

    def test_sealed_ties(self):
        stores = {a: Store(a) for a in "PDFU"}
        p = packet(0)
        for i in range(4 * COUNT + 2):
            item = (
                struct.pack("<I", i * 1000)
                + p[4:].ljust(ROOM - 4, b"\0")
                + bytes([127]) * 768
            )
            for s in stores.values():
                s.push(item)
        for a, s in stores.items():
            with self.assertRaises(ValueError):
                Store.read(s.data)
            s.close()
            self.assertEqual(len(s.data), SIZE)
            rows = Store.read(s.data)
            self.assertEqual(len(rows), COUNT)
            if a != "U":
                self.assertEqual(
                    [i for (i, _, _), _ in rows],
                    [4 * j + int(a == "D") for j in range(COUNT)],
                )
            with self.assertRaises(ValueError):
                s.push(item)
