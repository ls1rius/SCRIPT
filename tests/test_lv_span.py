import unittest
from test_lv_journal import book, packet
from script_core.lv_dispute import HEADER, ordinal, np, cv2
from script_core.lv_span import Span, victim


class TestSpan(unittest.TestCase):
    def test_victim(self):
        self.assertEqual(victim([0, 1, 2, 5], [1] * 4), 1)
        self.assertEqual(victim([0, 1, 2, 5], [1, 2, 1, 1]), 2)
        self.assertEqual(victim([0, 2, 4, 6], [1] * 4), 1)

    def test_stream(self):
        raw = cv2.imencode(".jpg", np.zeros((36, 64, 3), np.uint8))[1].tobytes()
        for a in "SW":
            d = Span("clip", book(), a)
            mat = d.matrix()
            for i, v in enumerate([1, 1, 2, 3] * 90):
                p = HEADER.pack(i * 1000, len(raw)) + raw
                key = np.frombuffer(packet(i, v)[-768:], np.int8)
                d.push(p, key, mat)
                if i == 3:
                    self.assertEqual(d.weight(1, 3), int(a == "W"))
                if i == 126:
                    d = Span.restore(d.encode())
            d.close()
            x = Span.restore(d.encode())
            pairs = x.pairs()
            self.assertEqual(len(pairs), 24)
            self.assertEqual(ordinal(pairs[0][1]), 2)
            self.assertEqual(ordinal(pairs[-1][1]), 359)
            self.assertEqual(x.log[1], ord(a))
