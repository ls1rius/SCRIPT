import unittest

from PIL import Image

from script_core.equal_bytes import LIMIT
from script_core.long_memory import encode
from script_core.online_retention import spread
from script_core.packet_stream import HEADER, PacketStream


class PacketChecks(unittest.TestCase):
    def test_stop_and_resume(self):
        frame = encode(Image.new("RGB", (336, 196), (31, 99, 240)), 0)
        _, length = HEADER.unpack_from(frame)
        for k in (64, 96, 128, 192):
            x = PacketStream(k)
            width = (LIMIT - 4) // k
            for n in range(1, k * 3 + 1):
                admitted = x.push(HEADER.pack(n, length) + frame[8 : 8 + length])
                want = spread(n, k)
                self.assertEqual(admitted, n - 1 in want)
                self.assertLessEqual(len(x.storage), LIMIT)
                self.assertEqual(x.n, n)
                if n in (k - 1, k + 1, 2 * k):
                    x = PacketStream.restore(bytes(x.storage), k)
                seen = [
                    HEADER.unpack_from(x.storage, 4 + width * j)[0] - 1
                    for j in range(min(k, n))
                ]
                self.assertEqual(seen, want)

    def test_reject_invalid(self):
        x = PacketStream(64)
        self.assertRaises(ValueError, x.push, None)
        with self.assertRaises(ValueError):
            PacketStream.restore(bytes(x.storage[:-1]), 64)
        x.storage[-1] = 7
        with self.assertRaises(ValueError):
            PacketStream.restore(x.storage, 64)
