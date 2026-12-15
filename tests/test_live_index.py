import io
import struct
import unittest

import numpy as np
from PIL import Image

from script_core.live_index import LiveIndex, tape
from script_core.long_memory import encode
from script_core.online_retention import spread
from script_core.sealed_index import BLOCK, DIM


def packet(i):
    b = encode(Image.new("RGB", (336, 196), (i % 250, 20, 50)), i * 1000)
    return b[: 8 + struct.unpack_from("<I", b, 4)[0]]


def vectors(images):
    return np.full(
        (len(images), DIM),
        np.array([img.getpixel((0, 0))[0] for img in images])[:, None],
        np.float16,
    )


class TestLive(unittest.TestCase):
    def test_round_trip(self):
        x = LiveIndex()
        for n in range(1, 245):
            ids = spread(n, 192)
            b = packet(n - 1) if n - 1 in ids else None
            x.push(b, vectors)
            self.assertEqual(list(x.records), ids)
            self.assertLess(len(x.pending), 16)
        data = x.dump()
        y = LiveIndex.restore(data)
        self.assertEqual(y.dump(), data)
        np.testing.assert_array_equal(
            y.retrieve_keys(vectors), x.retrieve_keys(vectors)
        )
        self.assertEqual(y.dump(), data)
        for bad in [data[:-1], data + b"x"]:
            with self.assertRaises(ValueError):
                LiveIndex.restore(bad)

    def test_scarce(self):
        packets = [packet(i) for i in range(23)]
        limit = 4 + sum(len(b) + 5 for b in packets[:16]) + 16 * BLOCK
        x = LiveIndex(limit)
        for b in packets[:16]:
            x.push(b, vectors)
        self.assertEqual(x.size, limit)
        self.assertEqual(len(x.pending), 0)
        _, evicted = x.push(packets[16], vectors)
        self.assertGreater(evicted, 0)
        self.assertEqual(len(x.records), 17)
        self.assertLessEqual(x.size, limit)
        k = x.retrieve_keys(vectors)
        self.assertEqual(k.shape, (17, DIM))
        self.assertEqual(len(x.pending), evicted + 1)  # new JPEG plus discarded keys

    def test_missing(self):
        x = LiveIndex()
        with self.assertRaises(ValueError):
            x.push(None, vectors)
        self.assertEqual(x.n, 0)
        self.assertEqual(list(tape(io.BytesIO(bytes(4)))), [None])
        with self.assertRaises(ValueError):
            list(tape(io.BytesIO(struct.pack("<I", 80))))


class TestProbe(unittest.TestCase):
    def test_padding_and_reversibility_at_193(self):
        from script.run_live_index import probe

        state = LiveIndex()
        for i in range(193):
            state.push(packet(i), vectors)
        self.assertEqual(len(state.pending), 1)
        x = state.dump()
        row = probe(x, vectors, lambda z: z.T[:3])
        self.assertEqual(row["differences"], 0)
        self.assertEqual(row["different_values"], 0)
        self.assertEqual(row["encodes_padded"], 16)
        self.assertEqual(state.dump(), x)


class TestWriteback(unittest.TestCase):
    def test_on_demand(self):
        state = LiveIndex()
        for i in range(192):
            state.push(packet(i), vectors, allowance=192)
        self.assertEqual(len(state.pending), 192)
        ref = state.retrieve_keys(vectors)
        np.testing.assert_array_equal(ref, state.retrieve_keys(vectors, writeback=True))
        x = LiveIndex.restore(state.dump())
        np.testing.assert_array_equal(
            ref, x.retrieve_keys(lambda _: self.fail("already cached"))
        )
        x.push(packet(192), vectors, allowance=192)
        self.assertEqual(x.pending, [192])

    def test_partial_fill(self):
        frames = [packet(i) for i in range(16)]
        size = 4 + sum(len(f) + 5 for f in frames) + 2 * BLOCK
        x = LiveIndex(size)
        for f in frames:
            x.push(f, vectors, allowance=192)
        ref = x.retrieve_keys(vectors)
        np.testing.assert_array_equal(ref, x.retrieve_keys(vectors, writeback=True))
        self.assertEqual(set(x.keys), {0, 8})
        self.assertEqual(len(x.dump()), size)
