import json, unittest
import numpy as np
from script_core.lv_journal import Journal, CUTS, ROOM, HEADER, SIZE, CAP, update


def book():
    words = {
        "fields": {
            f"h{j}": [str(i) for i in range(b - a)]
            for j, (a, b) in enumerate(zip(CUTS, CUTS[1:]))
        }
    }
    return (
        json.dumps(words).encode().ljust(4096, b"\0")
        + np.eye(64, 768, dtype=np.int8).tobytes()
    )


def packet(i, label=1, actor=1):
    key = np.zeros(768, np.int8)
    for a, b in zip(CUTS, [actor, 1, 1, 1, label]):
        key[a + b] = 127
    return (HEADER.pack(1000 * i, 1) + b"x").ljust(ROOM, b"\0") + key.tobytes()


class TestJournal(unittest.TestCase):
    def test_versions(self):
        m = Journal("clip", book())
        mat = m.matrix()
        for i, v in enumerate([1, 1, 2, 1, 2, 2, 0, 0, 2, 2]):
            m.push(packet(i, v), mat)
            if i == 2:
                self.assertIsNone(m.snapshot()["fields"]["h4"]["invalidated_at"])
                m = Journal.restore(m.encode())
        state = m.snapshot(2)["fields"]["h4"]
        self.assertEqual(
            (
                state["observation"],
                state["inferred"],
                state["valid_from"],
                state["invalidated_at"],
            ),
            ("2", "1", 1, 5),
        )
        self.assertEqual(state["supports"], [0, 1])
        self.assertEqual(m.snapshot(6)["fields"]["h4"]["invalidated_at"], 7)
        self.assertIsNone(m.snapshot(7)["fields"]["h4"]["inferred"])
        self.assertEqual(m.snapshot()["fields"]["h4"]["supports"], [8, 9])
        m.push(packet(10, 2, 2), mat)
        self.assertIsNone(m.snapshot()["fields"]["h4"]["inferred"])
        self.assertEqual(m.snapshot(9)["fields"]["h4"]["invalidated_at"], 10)
        with self.assertRaises(ValueError):
            m.push(packet(10), mat)
        self.assertTrue(update(m.at(10), (2, 1, 1, 1, 2), 193)[1])

    def test_rollover(self):
        m = Journal("long", book())
        mat = m.matrix()
        for i in range(CAP + 2):
            m.push(packet(i), mat)
        m.close()
        data = m.encode()
        self.assertEqual(len(data), SIZE)
        self.assertLessEqual(SIZE, 2**20)
        m = Journal.restore(data)
        with self.assertRaises(LookupError):
            m.snapshot(1)
        with self.assertRaises(ValueError):
            m.push(packet(CAP + 2), mat)
        self.assertIsNone(m.snapshot(2)["episode_start"])
        self.assertIsNone(m.snapshot(2)["fields"]["h4"]["supports"])
        self.assertEqual(m.evidence(0), packet(0))
        self.assertIsNone(m.evidence(3))
        self.assertEqual(m.snapshot()["fields"]["h4"]["supports"], [CAP, CAP + 1])
