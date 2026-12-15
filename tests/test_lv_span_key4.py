import unittest
from test_lv_journal import book, packet
from script_core.lv_dispute import HEADER, SIZE
from script_core.lv_span_key4 import Keyed, pack, unpack, encode, LIMIT, cv2, np


class TestKeyed(unittest.TestCase):
    def test_bytes(self):
        v = np.zeros(768, np.int8)
        v[:4] = [-128, 127, 0, 1]
        b = pack(v)
        self.assertEqual(len(b), 408)
        self.assertEqual(b[24], 224)
        np.testing.assert_array_equal(unpack(b)[:4], [-128, 128, 0, 0])
        with self.assertRaises(ValueError):
            unpack(b[:-1] + b"\xff")

    def test_restore(self):
        raw = cv2.imencode(
            ".jpg",
            np.random.default_rng(0).integers(0, 256, (36, 64, 3), dtype=np.uint8),
        )[1].tobytes()
        x = Keyed("clip", book(), "S")
        mat = x.matrix()
        for i, label in enumerate([1, 1, 2, 3] * 51):
            key = np.frombuffer(packet(i, label)[-768:], np.int8)
            x.push(HEADER.pack(1000 * i, len(raw)) + raw, key, mat)
        x.close()
        self.assertEqual(len(x.encode()), SIZE)
        y = Keyed.restore(x.encode())
        self.assertEqual(len(y.pairs()), 24)
        for i, v in y.thumbnails().items():
            self.assertEqual(np.count_nonzero(v), 5)
            self.assertIsNotNone(y.read_picture(i))
