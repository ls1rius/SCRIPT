import unittest

import numpy as np
from PIL import Image

from script.audit_recent_reserve import grid
from script_core.long_memory import encode
from script_core.pooled_key8 import DIM, HEADER, LIMIT, SLOT
from script_core.recent_key8 import RecentKey8


class RecentKey(unittest.TestCase):
    def test_policy(self):
        def embed(images):
            self.assertEqual(len(images), 4)
            return np.tile(np.arange(DIM), (4, 1))

        raw = encode(Image.new("RGB", (336, 196), (50, 101, 128)), 0)
        length = HEADER.unpack_from(raw)[1]
        for w in (8, 32):
            x = RecentKey8(w)
            for t in range(517):
                packet = HEADER.pack(1000 * t, length) + raw[8 : 8 + length]
                x.push(packet, embed)
                self.assertEqual(list(x.entries), grid(t + 1, w))
                self.assertLessEqual(x.size, LIMIT)
                if t in (13, 190, 195, 312, 488, 515):
                    x = RecentKey8.restore(x.dump(), w)
                if t >= 191 and t % 31 == 0:
                    x.flush(embed)
            with self.assertRaises(ValueError):
                RecentKey8.restore(x.dump(), 40 - w)
            with self.assertRaises(ValueError):
                x.push(None, embed)
            with self.assertRaises(ValueError):
                x.push(packet, embed)
            x.flush(embed)
            np.testing.assert_array_equal(
                x.matrix(), RecentKey8.restore(x.dump(), w).matrix()
            )

    def test_limits(self):
        with self.assertRaises(ValueError):
            RecentKey8(0)
        with self.assertRaises(ValueError):
            RecentKey8(32).push(HEADER.pack(0, SLOT) + bytes(SLOT), None)
