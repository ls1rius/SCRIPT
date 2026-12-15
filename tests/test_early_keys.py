import unittest

import numpy as np
from PIL import Image

from script_core.early_keys import STAMP, EarlyKeys
from script_core.long_memory import CAPACITY, encode
from script_core.online_retention import spread
from script_core.sealed_index import DIM, HEADER


def dummy(images):
    return np.zeros((len(images), DIM), dtype=np.float16)


class TestEarlyKeys(unittest.TestCase):
    def test_no_excess(self):
        data = encode(Image.new("RGB", (336, 196)), 0)
        buf = data[8 : 8 + HEADER.unpack_from(data)[1]]
        for stops in [{192, 217, 439, 739}, {192, 492, 730, 739}]:
            x = EarlyKeys()
            total = 0
            last = set()
            for n in range(1, 740):
                seq = spread(n, 192)
                packet = HEADER.pack(n, len(buf)) + buf if n - 1 in seq else None
                total += x.push(packet, dummy)
                self.assertLessEqual(len(x.state.pending), 42)
                if n % 43 == 0:
                    raw = x.dump()
                    self.assertLessEqual(len(raw), CAPACITY)
                    x = EarlyKeys.restore(raw)
                if n in stops:
                    self.assertEqual(total + len(x.state.pending), len(set(seq) - last))
                    x.query(dummy)
                    self.assertEqual(x.last, n)
                    self.assertEqual(len(x.dump()), STAMP.size + x.state.size)
                    last = set(seq)
                    total = 0

    def test_overdue_and_invalid(self):
        x = EarlyKeys()
        data = encode(Image.new("RGB", (336, 196)), 0)
        buf = data[8 : 8 + HEADER.unpack_from(data)[1]]
        with self.assertRaises(ValueError):
            x.query(dummy)
        for n in range(1, 590):
            packet = HEADER.pack(n, len(buf)) + buf if n - 1 in spread(n, 192) else None
            x.push(packet, dummy)
            if n == 192:
                x.query(dummy)
        self.assertGreater(x.state.n, x.deadline)
        self.assertLessEqual(len(x.state.pending), 48)
        with self.assertRaises(ValueError):
            EarlyKeys.restore(STAMP.pack(590) + x.state.dump())
        x.query(dummy)
        self.assertEqual(x.deadline, 889)
