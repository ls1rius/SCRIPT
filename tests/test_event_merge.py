import unittest
import numpy as np
from script_core.event_merge import retain, victim


class TestMerge(unittest.TestCase):
    def test_boundary(self):
        keys = [[1, 0], [0, 1], [1, 0], [1, 0], [1, 0]]
        self.assertEqual(victim(range(5), keys), 3)
        self.assertEqual(victim(range(5), None, False), 1)

    def test_prefix(self):
        x = np.random.default_rng(1).integers(-127, 128, (26, 20))
        for semantic in [True, False]:
            prev = []
            for n in range(1, 27):
                keep = retain(np.arange(n), x[:n], semantic, 6)
                self.assertEqual(len(keep), min(n, 6))
                self.assertTrue(set(keep) <= set(prev + [n - 1]))
                self.assertEqual((keep[0], keep[-1]), (0, n - 1))
                prev = keep

    def test_errors(self):
        with self.assertRaises(ValueError):
            victim([0, 2, 2], None, False)
        with self.assertRaises(ValueError):
            victim(range(4), np.zeros((4, 2)))

    def test_admission(self):
        from script_core.stream_merge import admit
        from script_core.online_retention import spread

        for i in list(range(1024)) + [1920, 3457, 6708, 12345, 1000000]:
            self.assertEqual(admit(i), i in spread(i + 1, 192))

    def test_serialized(self):
        from script_core.stream_merge import MergeBank, admit, HEADER, ROOM

        rng = np.random.default_rng(42)
        times, keys = [], []
        state = MergeBank()
        for i in range(510):
            record = None
            if admit(i):
                times.append(i)
                key = rng.integers(-127, 128, 768, dtype=np.int8)
                key[0] = 127
                keys.append(key)
                record = (HEADER.pack(i * 1000, 1) + b"a").ljust(
                    ROOM, b"\0"
                ) + key.tobytes()
            state.arrive(record, True)
            if i % 101 == 0:
                state = MergeBank.restore(bytes(state.storage))
        ids = retain(np.array(times), np.array(keys), True)
        self.assertEqual(state.times(), [times[j] for j in ids])
        np.testing.assert_array_equal(state.matrix(), np.array(keys)[ids])
        self.assertEqual(len(state.storage), 1048516)
