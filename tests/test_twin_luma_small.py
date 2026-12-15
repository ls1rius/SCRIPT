import unittest
from script_core.twin_luma_small import Luma, SIZE, YUV, CAP, Y


class TestLumaSmall(unittest.TestCase):
    def test_change(self):
        s = Luma("a", 2, 1)
        for i, v in enumerate([0, 23, 47, 47, 47, 47, 47, 47, 255, 255]):
            s.push(i, bytes([v]) * YUV)
            s = Luma.restore(s.data)
        self.assertEqual(s.version(1)["invalidated_at"], 2)
        self.assertEqual(s.version(5)["inferred_start"], 2)
        self.assertEqual(s.at(2)[1], Y * 24)
        self.assertIsNone(s.version()["invalidated_at"])
        self.assertTrue(s.version(1)["direct"])
        self.assertFalse(s.version(3)["direct"])
        s.close()
        self.assertEqual([r[0] for r, _ in s.read()], [1, 7])
        self.assertEqual(s.version(7)["supports"], [7])
        self.assertLessEqual(SIZE, 320 * 1024)
        with self.assertRaises(ValueError):
            s.push(10, bytes(YUV))

    def test_wrap(self):
        s = Luma("b", 4, 0)
        image = bytes(YUV)
        for i in range(CAP + 9):
            s.push(i, image)
        s = Luma.restore(s.data)
        self.assertIsNone(s.version()["inferred_start"])
        self.assertEqual(s.version()["supports"], [])
        with self.assertRaises(LookupError):
            s.version(8)
        with self.assertRaises(LookupError):
            s.version(CAP + 9)
        self.assertEqual(s.at(9)[0], 9)
        s.close()
        self.assertEqual([v[0] for v, _ in s.read()], [0, 4])

    def test_replacement(self):
        s = Luma("src", 2, 0)
        for i, v in enumerate([0, 1, 2, 8, 2, 55, 0, 66, 0]):
            s.push(i, bytes([v]) * YUV)
        self.assertFalse(s.version(0)["direct"])
        self.assertFalse(s.version(2)["direct"])
        self.assertEqual(sorted(j[0] for j in s.winners()), [5, 6])
