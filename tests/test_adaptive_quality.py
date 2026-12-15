import io
import unittest

import numpy as np
from PIL import Image

from script_core.adaptive_quality import LIMIT, AdaptiveBank, K
from script_core.online_retention import spread
from script_core.quality_codec import EXTRA, HEADER, LOW, STRIDE, options, rgb


def records():
    f = io.BytesIO()
    Image.new("RGB", (336, 196), "blue").save(f, "JPEG")
    packet = HEADER.pack(0, f.tell()) + f.getvalue()
    return options(packet)


class TestQuality(unittest.TestCase):
    def test_frozen_prefix(self):
        v = records()
        prior = np.ones(768, dtype=np.float32)
        bank = AdaptiveBank(prior)
        copy = None
        for i in range(649):
            if i in spread(i + 1, 192):
                key = np.full(768, 127, dtype=np.int8)
                key[: i % 25] = -127
                args = (i.to_bytes(4, "little") + v[4:LOW], key.tobytes(), v[-EXTRA:])
            else:
                args = ()
            before = set(bank.extra)
            bank.push(*args)
            self.assertLessEqual(bank.size, 2**20)
            self.assertTrue(set(bank.extra) <= before | {i})
            self.assertEqual(len(bank.extra), min(i + 1, K))
            if copy is not None:
                copy.push(*args)
                self.assertEqual(copy.extra, bank.extra)
            if i in (22, 192, 380):
                copy = AdaptiveBank.restore(bank.dump(), prior)
        self.assertEqual(copy.dump(), bank.dump())
        self.assertEqual(bank.size, LIMIT)
        self.assertEqual(bank.matrix().shape, (192, 768))
        self.assertEqual(bank.times(), [i / 1000 for i in spread(649, 192)])
        self.assertEqual(bank.image(0).size, (336, 196))

    def test_ties_invalid_and_empty(self):
        key = bytes([127]) * 768
        v = records()
        x = AdaptiveBank(np.zeros(768))
        self.assertEqual(AdaptiveBank.restore(x.dump()).n, 0)
        with self.assertRaises(ValueError):
            x.push()
        for i in range(65):
            x.push(i.to_bytes(4, "little") + v[4:LOW], key, v[-EXTRA:])
        self.assertNotIn(64, x.extra)
        self.assertEqual(x.image(64).size, (336, 196))
        for pos in [4, 27, 28 + LOW - 1, -1]:
            bad = bytearray(x.dump())
            bad[pos] ^= 1
            with self.assertRaises(ValueError):
                AdaptiveBank.restore(bad)
        with self.assertRaises(ValueError):
            AdaptiveBank.restore(x.dump()[:-1])

    def test_terminal_eviction_does_not_resurrect(self):
        b = AdaptiveBank(np.ones(768))
        v = records()
        for i in range(193):
            k = np.full(768, 127, dtype=np.int8)
            if i >= 64:
                k[0 : 100 if i == 192 else 1] = -127
            b.push(i.to_bytes(4, "little") + v[4:LOW], k.tobytes(), v[-EXTRA:])
        self.assertTrue(set(b.extra).issubset(set(range(64)) | {192}))
        self.assertNotIn(64, b.extra)

    def test_large_source(self):
        f = io.BytesIO()
        Image.fromarray(
            np.random.default_rng(112).integers(0, 256, (196, 336, 3), dtype=np.uint8)
        ).save(f, "JPEG", quality=22)
        self.assertGreater(f.tell(), EXTRA)
        v = options(HEADER.pack(100, f.tell()) + f.getvalue())
        self.assertEqual(len(v), STRIDE)
        for data, isextra in [
            (v[:LOW], False),
            (v[LOW:-EXTRA], False),
            (v[-EXTRA:], True),
        ]:
            self.assertEqual(rgb(data, extra=isextra).size, (336, 196))
