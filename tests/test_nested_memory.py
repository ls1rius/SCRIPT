import random
import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from script_core.long_memory import CAPACITY, COUNT, HEIGHT, SLOT, WIDTH, encode
from script_core.nested_memory import HEADER, NestedMemory, load_nested, rank
from script_core.online_retention import spread


class NestedTests(unittest.TestCase):
    def test_spread_equivalence(self):
        for n in [1, 2, 7, 31, 97, 192, 193, 501, 7162, 14400]:
            order = sorted(range(n), key=rank)
            for k in [1, 3, 16, 45, 128, 192, 193, 221, 256, 777, 1000, 15000]:
                self.assertEqual(sorted(order[:k]), spread(n, k))

    def test_every_prefix(self):
        rng = random.Random(47)
        for cap in [SLOT + HEADER + 4, 90000, CAPACITY]:
            memory = NestedMemory(cap)
            previous = set()
            sizes = {}
            order = []
            for i in range(1200):
                length = rng.choice([1, SLOT - 8, rng.randint(100, 16376)])
                memory.push(struct.pack("<II", i * 1000, length) + bytes(length))
                sizes[i] = 12 + length
                order.append((rank(i), i))
                order.sort()
                expected = set()
                size = HEADER
                for _, idx in order:
                    if size + sizes[idx] > cap:
                        break
                    expected.add(idx)
                    size += sizes[idx]
                current = set(memory.indices())
                self.assertEqual(expected, current)
                self.assertEqual(memory.size, size)
                self.assertLessEqual(current, previous | {i})
                if cap == CAPACITY:
                    self.assertLessEqual(set(spread(i + 1, COUNT)), current)
                previous = current

    def test_roundtrip(self):
        mem = NestedMemory(100000)
        image = Image.new("RGB", (WIDTH, HEIGHT), "red")
        for i in range(223):
            mem.push(encode(image, i * 1000))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "nested.mem"
            mem.save(path)
            n, t, images = load_nested(path)
            self.assertEqual(n, 223)
            self.assertEqual(t, mem.indices())
            self.assertEqual(len(images), len(t))
            self.assertEqual(images[-1].size, image.size)
