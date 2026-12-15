import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from script.report_long_memory import compare
from script_core.long_memory import HEIGHT, WIDTH
from script_core.variable_memory import ByteMemory, packet, unpack


class VariableTests(unittest.TestCase):
    def test_temporal_eviction(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), "black")
        event = Image.new("RGB", (WIDTH, HEIGHT), "white")
        seq = [
            packet(im, t * 1000)
            for t, im in enumerate([image, event, image, image, image])
        ]
        for content in [True, False]:
            bank = ByteMemory(content, capacity=4 + sum(map(len, seq[:4])))
            for buf in seq:
                old = set(bank.packets)
                bank.push(buf)
                self.assertTrue(set(bank.packets) <= old | {buf})
            self.assertEqual(seq[1] in bank.packets, content)
            self.assertEqual([bank.packets[0], bank.packets[-1]], [seq[0], seq[-1]])

    def test_byte_limit(self):
        rng = np.random.default_rng(43)
        memories = [ByteMemory(c, capacity=70000) for c in [True, False]]
        for n in range(200):
            arr = rng.integers(0, 256, size=(HEIGHT, WIDTH, 3), dtype="uint8")
            if n % 4 == 0:
                arr[:] = 0
            buf = packet(Image.fromarray(arr), n * 1000)
            for bank in memories:
                bank.push(buf)
                self.assertEqual(bank.size, 4 + sum(map(len, bank.packets)))
                self.assertLessEqual(bank.size, 70000)
        with tempfile.TemporaryDirectory() as tmp:
            for bank in memories:
                p = Path(tmp) / str(bank.content)
                bank.save(p)
                count, times, frames = unpack(p)
                self.assertEqual(count, 200)
                self.assertEqual(len(frames), len(bank.packets))
                self.assertEqual([times[0], times[-1]], [0.0, 199.0])

    def test_cluster(self):
        group = [{"key": v, "ok": {"a": True, "b": False}} for v in range(10)]
        self.assertEqual(
            compare("a", "b", group)["video_bootstrap_95pp"], [100.0, 100.0]
        )
        self.assertIsNone(compare("a", "b", group[:9])["video_bootstrap_95pp"])
