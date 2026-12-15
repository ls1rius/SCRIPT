import sys, unittest, io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_lv_journal import book, packet
from script_core.lv_conflict import inspect_field
from script_core.lv_mini import Mini, HEADER
from PIL import Image
import numpy as np


class ConflictTest(unittest.TestCase):
    def setUp(self):
        self.s = Mini("stream", book())
        self.mat = self.s.matrix()
        buf = io.BytesIO()
        Image.new("RGB", (30, 30)).save(buf, "JPEG")
        self.jpeg = buf.getvalue()

    def push(self, v, actor=1):
        n = self.s.header[2]
        self.s.push(
            HEADER.pack(n, len(self.jpeg)) + self.jpeg,
            np.frombuffer(packet(n, v, actor)[-768:], np.int8),
            self.mat,
        )

    def test_history(self):
        for v in [1, 1, 2]:
            self.push(v)
        a = inspect_field(self.s, "h4")
        self.assertEqual(
            (a["status"], a["belief_code"], a["forecast_code"], a["observation_code"]),
            ("disputed", 1, 1, 2),
        )
        self.assertEqual(a["belief_image"]["pair"], [0, 1])
        self.assertEqual(a["observation_image"], 2)
        for v in [1, 2, 2, 0, 0, 1, 1]:
            self.push(v)
        self.push(1, 2)
        self.s = Mini.restore(self.s.encode())
        self.assertEqual(inspect_field(self.s, "h4", 2), a)
        self.assertEqual(inspect_field(self.s, "h4", 4)["forecast_code"], 2)
        for t, c in [(2, "replacement"), (5, "withdrawn"), (9, "reset")]:
            self.assertEqual(
                inspect_field(self.s, "h4", t, retrospective=True)["invalidated"][
                    "cause"
                ],
                c,
            )
        self.assertEqual(inspect_field(self.s, "h4")["status"], "unconfirmed")
        self.assertEqual(inspect_field(self.s, "h4", 9)["belief_image"]["pair"], [8, 9])

    def test_expiration(self):
        for i in range(8800):
            self.push(1 if i < 3 else 2 + (i % 2))
        self.s.close()
        self.assertEqual(inspect_field(self.s, "h4")["trace"], "history_expired")
        with self.assertRaises(LookupError):
            inspect_field(self.s, "h4", 2)
        with self.assertRaises(LookupError):
            inspect_field(self.s, "h4", 8800)
