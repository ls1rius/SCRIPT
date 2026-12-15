import unittest
from script_core.twin_luma_history import History, IMAGE, ARMS, SIZE, COUNT, IDX
from script_core.twin_luma_small import YUV


class TestHistory(unittest.TestCase):
    def test_partial(self):
        for a in ARMS:
            s = History("branch", a)
            for i in range(9):
                s.push(i, bytes([50 * int(i >= 6)]) * YUV, bytes([i]) * IMAGE)
                s = History.restore(s.encode())
            s.close()
            s = History.restore(s.encode())
            self.assertEqual(s.sites(), [0, 4 if a[0] == "F" else 6, 8])
            self.assertEqual(s.query(0)[1:], (0, bytes(YUV)))
            self.assertEqual(s.query(5)[0]["invalidated_at"], 6)
            self.assertEqual(s.query(6)[1], None if a[0] == "F" else 6)
            self.assertEqual(s.query()[1:], (8, bytes([8]) * IMAGE))
            self.assertEqual(len(s.encode()), SIZE)
            with self.assertRaises(ValueError):
                s.close()

    def test_victim(self):
        for a in ("FT", "FW"):
            s = History("branch", a)
            for i in range((COUNT + 4) * 4):
                s.push(i, bytes(YUV), bytes(IMAGE))
            s.close()
            self.assertEqual(len(set(s.sites())), COUNT)
            self.assertEqual(0 in s.sites(), a == "FW")
            self.assertIn((COUNT + 3) * 4, s.sites())
            IDX.pack_into(s.buf(1), 0, s.index(0))
            with self.assertRaises(ValueError):
                History.restore(s.encode())
