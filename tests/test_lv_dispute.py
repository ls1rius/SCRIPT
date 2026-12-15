import unittest
from test_lv_journal import book, packet
from script_core.lv_dispute import (
    Dispute,
    HEADER,
    ordinal,
    np,
    cv2,
    SIZE,
    LIMIT,
    SCRATCH,
    TH,
)
from script_core.lv_expand import Expanded


class TestDispute(unittest.TestCase):
    def test_pair(self):
        raw = cv2.imencode(".jpg", np.zeros((36, 64, 3), np.uint8))[1].tobytes()
        for mode, left in [("A", 2), ("P", 1)]:
            d = Dispute("clip", book(), mode)
            e = Expanded("clip", book())
            mat = d.matrix()
            for i, v in enumerate([1, 1, 2, 3] * 100):
                p = HEADER.pack(i * 1000, len(raw)) + raw
                key = np.frombuffer(packet(i, v)[-768:], np.int8)
                d.push(p, key, mat)
                e.push(p, key, mat)
                if i == 3:
                    d = Dispute.restore(d.encode())
                    self.assertEqual(list(map(ordinal, d.pairs()[-1])), [left, 3])
            d.close()
            e.close()
            self.assertEqual(len(d.encode()), SIZE)
            d = Dispute.restore(d.encode())
            self.assertEqual(d.stripped(), e.encode())
            self.assertEqual(len(d.pairs()), LIMIT)
            for i in range(400):
                self.assertEqual(d.evidence(i), e.evidence(i))
            for pair in d.pairs():
                for t in pair:
                    i = ordinal(t)
                    self.assertEqual(d.query(i)["observation_image"], i)
                    self.assertIsNotNone(d.read_picture(i))
            with self.assertRaises(LookupError):
                d.query(400)

    def test_shrink(self):
        class Tiny(Dispute):
            def regions(self):
                yield 64, 64 + SCRATCH + 2 * TH

        d = Tiny("clip", book(), "P")
        buf = bytearray(SCRATCH) + bytearray([1]) * 2 * TH + bytearray([2]) * 2 * TH
        self.assertEqual(d.repack(buf, 2, len(buf))[1], 1)
        self.assertEqual(d.pairs(), [(bytes([2]) * TH,) * 2])
