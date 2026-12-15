import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from script_core.equal_bytes import LIMIT, SMALL, load_small, transcode
from script_core.live_index import LiveIndex
from script_core.long_memory import CAPACITY, COUNT, SLOT, encode
from script_core.online_retention import spread
from script_core.reserved_index import BLOCK, FLOOR, POOL, ReservedIndex, budget, fit
from script_core.sealed_index import DIM, HEADER, decode


def dummy(images):
    return np.zeros((len(images), DIM), dtype=np.float16)


def noisy():
    return Image.fromarray(
        np.random.default_rng(746).integers(0, 256, (196, 336, 3), dtype=np.uint8)
    )


class TestBudget(unittest.TestCase):
    def test_floor(self):
        for target in [SLOT, 13500, 8700]:
            retained = []
            for _ in range(COUNT):
                n = min(target, budget(retained))
                self.assertGreaterEqual(n, FLOOR)
                retained.append(n)
            self.assertLessEqual(sum(retained), POOL)
            self.assertGreaterEqual(budget(retained[:-1]), retained[-1])

    def test_stress(self):
        image = encode(noisy(), 0)
        size = HEADER.unpack_from(image)[1]

        # Add bytes after end-of-image for a worst-case reserved slot.
        def packet(i):
            return HEADER.pack(i, SLOT - 8) + image[8:]

        original = LiveIndex()
        state = ReservedIndex()
        self.assertGreater(size, SMALL - 8)
        for i in range(380):
            p = packet(i) if i in spread(i + 1, COUNT) else None
            state.push(p, dummy)
            original.push(p, dummy, allowance=COUNT)
            self.assertLessEqual(state.size + BLOCK * len(state.pending), CAPACITY)
            if i in [191, 216, 325]:
                state.retrieve_keys(dummy, writeback=True)
                self.assertFalse(state.pending)
                state = ReservedIndex.restore(state.dump())
                self.assertIsInstance(state, ReservedIndex)
        with self.assertRaises(ValueError):
            ReservedIndex.restore(original.dump())

    def test_slots(self):
        image = noisy()
        data = encode(image, 1)
        packet = data[: 8 + HEADER.unpack_from(data)[1]]
        self.assertEqual(fit(packet, SLOT), packet)
        self.assertEqual(decode(fit(packet, SMALL)[8:]).size, image.size)
        small = encode(Image.new("RGB", image.size), 1)
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "original"
            dst = Path(d) / "small"
            src.write_bytes(
                struct.pack("<I", COUNT)
                + b"".join(
                    struct.pack("<I", i * 1000) + (data if i == 0 else small)[4:]
                    for i in range(COUNT)
                )
            )
            lengths = transcode(src, dst)
            self.assertEqual(dst.stat().st_size, COUNT * SMALL + 4)
            self.assertLessEqual(dst.stat().st_size, LIMIT)
            self.assertGreater(lengths[0][0], lengths[0][1])
            self.assertEqual(lengths[1][0], lengths[1][1])
            self.assertEqual(load_small(dst)[1], list(range(COUNT)))
            dst.write_bytes(dst.read_bytes()[:-1] + b"x")
            with self.assertRaises(ValueError):
                load_small(dst)
