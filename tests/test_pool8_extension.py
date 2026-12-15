import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from script.capture_pool8 import check
from script.run_pool8_extension import replay
from script_core.long_memory import COUNT, encode
from script_core.online_retention import spread
from script_core.sealed_index import HEADER


class TestExtension(unittest.TestCase):
    def test_tape_and_two_schedules(self):
        def encode4(images):
            self.assertEqual(len(images), 4)
            return np.stack(
                [np.arange(768) + img.getpixel((0, 0))[1] for img in images]
            )

        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "test.tape"
            fixed = Path(tmp) / "fixed"
            saved = {}
            n = 608
            with f.open("wb") as w:
                for i in range(n):
                    if i not in spread(i + 1, COUNT):
                        w.write(bytes(4))
                        continue
                    packet = encode(Image.new("RGB", (336, 196), (0, i % 256, 10)), i)
                    saved[i] = packet
                    size = 8 + HEADER.unpack_from(packet)[1]
                    w.write(struct.pack("<I", size) + packet[:size])
            fixed.write_bytes(
                struct.pack("<I", n) + b"".join(saved[i] for i in spread(n, COUNT))
            )
            self.assertEqual(check(f, fixed), (n, len(saved)))
            rec = {"n": n, "accepted": len(saved)}
            x, a = replay(f, rec, True, encode4)
            y, b = replay(f, rec, False, encode4)
            self.assertEqual((a["queries"], b["queries"]), (4, 1))
            self.assertEqual(x.dump(), y.dump())
            self.assertEqual(a["digest"], b["digest"])
            fixed.write_bytes(fixed.read_bytes()[:-1])
            self.assertRaises(AssertionError, check, f, fixed)
