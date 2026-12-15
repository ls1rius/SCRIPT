import unittest
import itertools
import numpy as np
import cv2
from script_core.twin_ledger import Ledger, CAP, SIZE, LIVE, HEAD, YUV, SHAPE, spread
from script.report_twin_ledger import ordered, score, examine


class TestLedger(unittest.TestCase):
    def test_retention_and_wrap(self):
        self.assertLessEqual(SIZE, 2**20)
        s = Ledger()
        a = np.eye(33, 768, dtype=np.float32)
        img = np.zeros(SHAPE, dtype=np.uint8)
        for i in range(CAP + 6):
            if i < 110:
                img.fill(i)
            key = a[int(i >= 3)].astype(np.int8) * 127
            s.push(i / 4, img, key, a)
            if i in (4, 100, 2047):
                s = Ledger(bytes(s.data))
                self.assertEqual(list(dict(s.slots())), spread(i + 1, 8))
                self.assertEqual(s.at(i)[2], 2)
                self.assertFalse(s.version(i)["stale_link"])
                if i == 100:
                    examine(s)
                    for j, (k, t) in enumerate(s.slots()):
                        self.assertTrue(s.version(k)["live"])
                        start = HEAD.size + j * (LIVE.size + YUV) + LIVE.size
                        ref = cv2.cvtColor(
                            np.full(SHAPE, k, dtype=np.uint8), cv2.COLOR_RGB2YUV_I420
                        )
                        self.assertEqual(ref.tobytes(), s.data[start : start + YUV])
                        self.assertEqual(t, k / 4)
                    self.assertFalse(s.version(1)["live"])
        self.assertTrue(s.version(s.n - 1)["stale_link"])
        with self.assertRaises(IndexError):
            s.at(5)
        with self.assertRaises(ValueError):
            s.push(0, img, key, a)

    def test_order(self):
        rng = np.random.default_rng(88)
        for n in range(1, 10):
            for k in range(1, n + 1):
                z = rng.normal(size=(n, k))
                brute = max(
                    sum(z[i, j] for j, i in enumerate(seq)) / k
                    for seq in itertools.combinations(range(n), k)
                )
                self.assertAlmostEqual(ordered(z), brute)

    def test_flip(self):
        q = dict(
            task="EOR",
            question="which order?",
            options=["blue, then red.", "red, then blue."],
        )
        f = {"blue": [1.0, 0.0], "red": [0.0, 1.0]}
        x = np.eye(2)
        self.assertEqual(score(q, f, x), [0.5, -0.5])
        self.assertEqual(score(q, f, x[::-1]), [-0.5, 0.5])
