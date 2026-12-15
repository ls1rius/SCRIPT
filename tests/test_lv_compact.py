import unittest
from script_core.lv_compact import *
from script_core.lv_journal import Journal


class CompactTest(unittest.TestCase):
    def test_rollover(self):
        book = bytes(BOOK)
        ref = Journal("test", book)
        obj = Compact("test", book)
        mat = np.eye(64, 768, dtype=np.float32)
        row = np.ones(768, dtype=np.int8)
        for i in range(CAP + 51):
            row[:64] = 1
            for j in (2, 14, 26 + (i // 3) % 7, 40 + (i // 5) % 8, 54 + (i // 7) % 5):
                row[j] = 120
            if i % 257 == 31:
                row[128:] *= -1
            pkt = HEADER.pack(100 * i, 0).ljust(ROOM, b"\0") + row.tobytes()
            for store in (obj, ref):
                store.push(pkt, mat)
            if i in (0, 15, 16, CAP - 1, CAP, CAP + 15, CAP + 16, CAP + 50):
                obj = Compact.restore(obj.encode())
                first = max(0, i - CAP + 1)
                for j in range(first, min(first + 34, i + 1)):
                    self.assertEqual(ref.at(j), obj.at(j))
                self.assertEqual(obj.at(i), ref.at(i))
                with self.assertRaises(LookupError):
                    obj.at(first - 1)
        obj.close()
        assert np.array_equal(obj.records(), ref.records())
        for i in range(51, CAP + 51):
            self.assertEqual(obj.at(i), ref.at(i))
        with self.assertRaises(ValueError):
            obj.push(pkt, mat)
