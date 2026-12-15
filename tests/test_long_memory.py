import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from script.run_history_reader import order_arms
from script_core.long_memory import (
    CAPACITY,
    COUNT,
    HEIGHT,
    WIDTH,
    Memory,
    choose,
    interval,
    load,
)
from script_core.online_retention import spread


class TestLongMemory(unittest.TestCase):
    def test_order(self):
        a, b = [{"arms": {"spread16": list(range(16))}} for _ in range(2)]
        for c in (a, b):
            order_arms(c, "pair", False)
        self.assertEqual(a, b)
        for arm in ("reverse", "shuffle"):
            self.assertEqual(a["clock"][arm], list(range(16)))
            self.assertEqual(sorted(a["arms"][arm]), a["clock"][arm])
            self.assertNotEqual(a["arms"][arm], a["clock"][arm])

    def test_stream(self):
        for k in (16, COUNT):
            previous = set()
            for n in range(1, 10001):
                current = set(spread(n, k))
                self.assertLessEqual(current, previous | {n - 1})
                self.assertEqual(len(current), min(k, n))
                previous = current

    def test_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(123)
            im = Image.fromarray(
                rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
            )
            for compressed in (False, True):
                m = Memory(compressed)
                for t in range(391):
                    m.push(im, t * 1000)
                path = Path(tmp) / f"memory-{compressed}"
                m.save(path)
                self.assertLessEqual(path.stat().st_size, CAPACITY)
                n, times, frames = load(path, compressed)
                self.assertEqual(times, spread(n, m.limit))
                if not compressed:
                    self.assertEqual(frames[-1].tobytes(), im.tobytes())

    def test_queries(self):
        for n in [192, 193, 256, 4095, 5700]:
            times = spread(n, COUNT)
            self.assertTrue(set(spread(n, 16)) <= set(times))
            selected = choose(np.arange(COUNT), times)
            self.assertEqual(len(set(selected["strat"])), 16)
            self.assertEqual(selected["top"], list(range(COUNT - 16, COUNT)))
        self.assertIsNone(interval("None-None"))
        self.assertIsNone(interval("10:20-10:19"))
        self.assertEqual(interval("115:05-115:05"), (6905, 6906))


if __name__ == "__main__":
    unittest.main()
