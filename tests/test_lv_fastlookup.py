import unittest
import numpy as np
from script_core.lv_expand import CAP, BOOK, HEADER, Expanded
from script_core.lv_fastlookup import Fast


class TestFast(unittest.TestCase):
    def test_rollover(self):
        obj = Expanded("synthetic", bytes(BOOK))
        mat = np.eye(64, 768, dtype=np.float32)
        row = np.ones(768, dtype=np.int8)
        self.assertEqual(len(Fast.restore(obj.encode()).records()), 0)
        for i in range(CAP + 39):
            row[:64] = 1
            for j in (2, 14, 25 + (i // 3) % 7, 39 + (i // 5) % 8, 53 + (i // 7) % 5):
                row[j] = 120
            if i % 257 == 31:
                row[128:] *= -1
            obj.push(HEADER.pack(100 * i, 1) + b"x", row, mat)
            if i in (
                0,
                1,
                15,
                16,
                31,
                32,
                CAP - 1,
                CAP,
                CAP + 14,
                CAP + 15,
                CAP + 16,
                CAP + 38,
            ):
                fast = Fast.restore(obj.encode())
                self.assertEqual(fast.encode(), obj.encode())
                first = max(0, i - CAP + 1)
                with self.assertRaises(LookupError):
                    fast.at(first - 1)
                for j in range(first, min(first + 50, i + 1)):
                    self.assertEqual(obj.at(j), fast.at(j))
                self.assertEqual(obj.at(i), fast.at(i))
                self.assertTrue(np.array_equal(obj.records(), fast.records()))
        for i in range(39, CAP + 39):
            self.assertEqual(fast.at(i), obj.at(i))
