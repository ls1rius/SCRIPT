import io
import itertools
import unittest

import numpy as np
from PIL import Image

from script_core.nested_memory import rank
from script_core.online_retention import spread
from script_core.packet_key8 import quantize
from script_core.prefix_credits import HEADER, LIMIT, SMALL, SPARE, CreditBank, cap
from script_core.quality_codec import EXTRA, LOW, options


class TestReserve(unittest.TestCase):
    def test_exact_worst_suffix(self):
        for n in range(6):
            for a in itertools.product((SMALL - 100, SMALL, SMALL + 40), repeat=n):

                def safe(sequence):
                    return all(
                        sum(sequence[:j]) <= j * SMALL + SPARE
                        for j in range(1, len(sequence) + 1)
                    )

                if not safe(a):
                    with self.assertRaises(ValueError):
                        cap(a, 0)
                    continue
                for i in range(n + 1):
                    lim = cap(a, i)
                    self.assertGreaterEqual(lim, SMALL)
                    self.assertTrue(safe(a[:i] + (lim,) + a[i:]))
                    self.assertFalse(safe(a[:i] + (lim + 1,) + a[i:]))

    def test_late_savings_cannot_fund_earlier(self):
        self.assertEqual(cap([SMALL, SMALL - 1000], 0), SMALL + SPARE)
        self.assertEqual(cap([SMALL, SMALL - 1000], 2), SMALL + SPARE + 1000)

    def test_actual_inputs(self):
        f = io.BytesIO()
        Image.new("RGB", (336, 196), "green").save(f, "JPEG")
        x = CreditBank(None)
        y = CreditBank(None)
        code = np.ones(768, dtype=float)
        for i in range(5):
            p = HEADER.pack(i, f.tell()) + f.getvalue()
            x.push(p, lambda im: code)
            buf = options(p)
            y.replay(buf[LOW:-EXTRA], buf[-EXTRA:], quantize(code).tobytes())
        self.assertEqual(x.dump(), y.dump())
        self.assertEqual(x.image(0).size, (336, 196))
        self.assertEqual(CreditBank.restore(y.dump()).times(), y.times())

    def test_causal_suffix(self):
        x = CreditBank(None)
        rng = np.random.default_rng(125)
        restored = None
        for i in range(902):
            sites = spread(i + 1, 192)
            if i in sites:
                key = np.zeros(768, dtype=np.int8)
                key[i % 768] = 127
                args = (
                    i,
                    key.tobytes(),
                    bytes(rng.integers(1500, 4686).item()),
                    bytes(6850),
                )
                x.admit(*args)
                if restored:
                    restored.admit(*args)
            else:
                self.assertIsNone(x.push(None, None))
                if restored:
                    restored.push(None, None)
            self.assertEqual(sites, list(x.records))
            self.assertLessEqual(x.size, LIMIT)
            if i % 150 == 0:
                if restored:
                    self.assertEqual(restored.dump(), x.dump())
                restored = CreditBank.restore(x.dump())
            if i % 7 == 0:
                ordered = sorted(sites, key=rank)
                sizes = np.cumsum([len(x.records[j]) - SMALL for j in ordered])
                self.assertLessEqual(sizes.max(), SPARE)
        self.assertEqual(restored.dump(), x.dump())
        with self.assertRaises(ValueError):
            CreditBank.restore(x.dump()[:-1])

    def test_reject_oversized_protected_prefix(self):
        v = HEADER.pack(0, 5000) + bytes(5000) + bytes([127]) * 768
        with self.assertRaises(ValueError):
            CreditBank.restore((1).to_bytes(4, "little") + v)
