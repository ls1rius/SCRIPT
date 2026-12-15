import unittest
from script_core.evicted_stream import (
    HistoryWriter,
    SMALL,
    HEADER,
    ROOM,
    read_history,
    admit,
    region,
)
from script_core.online_retention import spread


def make(i, free):
    n = ROOM - 8 - free
    return HEADER.pack(i, n) + b"a" * n + bytes(free) + bytes([127]) * (SMALL - ROOM)


class TestHistory(unittest.TestCase):
    def test_tiny_space(self):
        for free in [0, 1, 2]:
            w = HistoryWriter()
            evicted = []
            for i in range(223):
                acc = admit(i)
                if acc and i >= 192:
                    old = set(spread(i, 192)) - set(spread(i + 1, 192))
                    evicted.append(old.pop())
                w.push(make(i, free) if acc else None)
            blob = read_history(HistoryWriter.restore(bytes(w.storage)).storage)
            count = max(0, (192 * free - 4) // 100)
            self.assertEqual(len(blob), count * 100)
            self.assertEqual(
                [
                    int.from_bytes(blob[j : j + 4], "little")
                    for j in range(0, len(blob), 100)
                ],
                evicted[len(evicted) - count :],
            )

    def test_bad_input(self):
        w = HistoryWriter()
        for i in range(192):
            w.push(make(i, 10))
        with self.assertRaises(ValueError):
            w.push(make(190, 10))
        with self.assertRaises(ValueError):
            w.push(None)
        data = bytearray(w.storage)
        data[region(data, 0).start] = 255
        with self.assertRaises(ValueError):
            HistoryWriter.restore(data)
        self.assertEqual(w.n, 192)

    def test_sequence(self):
        w = HistoryWriter()
        for i in range(500):
            w.push(make(i, 20) if admit(i) else None)
            if i % 50 == 0:
                w = HistoryWriter.restore(bytes(w.storage))
        self.assertEqual(len(w.storage), 1048516)
        self.assertEqual(HistoryWriter.__slots__, ("storage",))


if __name__ == "__main__":
    unittest.main()
