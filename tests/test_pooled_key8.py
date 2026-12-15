import unittest

import numpy as np
from PIL import Image

from script_core.compact_reader import read_compact
from script_core.long_memory import encode
from script_core.online_retention import spread
from script_core.pooled_key8 import (
    BASE,
    COUNT,
    DIM,
    HEADER,
    LIMIT,
    ROOM,
    SLOT,
    SMALL,
    PooledKey8,
)


def packet(i, size):
    blob = encode(Image.new("RGB", (336, 196), (i % 250, 10, 50)), i)
    return HEADER.pack(i, size - 8) + blob[8:size]


def fake(images):
    assert len(images) == 4
    return np.stack([np.arange(DIM) - im.getpixel((0, 0))[0] for im in images])


class TestPool(unittest.TestCase):
    def test_maximum_and_overflow(self):
        x = PooledKey8()
        for j in range(COUNT):
            x.push(packet(j, ROOM), fake)
        self.assertEqual(x.size, BASE + COUNT * SMALL)
        before = x.dump()
        self.assertRaises(ValueError, x.push, packet(COUNT, SLOT), lambda imgs: [])
        self.assertEqual(x.dump(), before)
        self.assertEqual(x.push(packet(COUNT, SLOT), fake), (1, 0))
        self.assertEqual(x.pending, [])
        self.assertLessEqual(x.size, LIMIT)
        np.testing.assert_array_equal(x.matrix(), x.canonical().matrix())
        self.assertEqual(PooledKey8.restore(x.dump()).dump(), x.dump())
        for bad in (
            before[:-1],
            before + b"x",
            before[:4] + b"\xff" + before[5:],
            before[:-DIM] + bytes(DIM),
        ):
            self.assertRaises(ValueError, PooledKey8.restore, bad)

    def test_history(self):
        x, y = PooledKey8(), PooledKey8()
        for i in range(675):
            p = packet(i, 2424) if i in spread(i + 1, COUNT) else None
            for stream in (x, y):
                stream.push(p, fake)
                self.assertLessEqual(len(stream.pending), 3)
            if i in (0, 129, 194, 499):
                x = PooledKey8.restore(x.dump())
            if i >= 191 and i % 7 == 0:
                y.flush(fake)
            if i in (211, 397, 674):
                x.flush(fake)
                y.flush(fake)
                self.assertEqual(x.dump(), y.dump())
                self.assertEqual(
                    x.canonical().times(), [j / 1000 for j in spread(i + 1, COUNT)]
                )

    def test_reader_pending(self):
        x = PooledKey8()
        for j in range(193):
            x.push(packet(j, 8192), fake)
        self.assertEqual(len(x.pending), 1)
        before = x.dump()
        timed, cost = read_compact(x, "At 00:01?", None)
        self.assertEqual(cost, 0)
        self.assertEqual(x.dump(), before)
        frames, cost = read_compact(
            x, "topic?", lambda s, v: np.arange(len(v)), encode=fake
        )
        self.assertEqual(cost, 4)
        self.assertEqual(len(x.pending), 0)
        self.assertEqual(
            [(t, im.tobytes()) for t, im in frames],
            [(t, im.tobytes()) for t, im in timed],
        )
