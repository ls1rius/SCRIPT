import unittest

from script.audit_event_nlq import retrieve
from script_core.delta_events import compress, ingest, unpack
from script_core.event_log import Log
from script_core.open_events import fingerprint, push, restore
from script_core.structured_events import SIZE, SLOTS, Table
from script_core.typed_log import append, decode


class TestStructure(unittest.TestCase):
    def test_prefix_archive(self):
        for mode in ["adaptive", "phase1", "phase4", "verb"]:
            b = Table()
            writes = []
            for i, w in enumerate([1, 1, 1, 2, 3, 2, 2, 2, 2], 1):
                n, _phase, c, e = b.push(11, w, i, mode, lambda x, y: int(x != y))
                if c:
                    writes.append(n)
                self.assertFalse(e)
                self.assertEqual(b.at(11), (i, i, w))
                b = Table(bytes(b.data))
                self.assertEqual(len(b.data), SIZE)
            self.assertEqual(
                writes,
                {
                    "adaptive": [1, 4, 9],
                    "phase1": [1, 2, 6],
                    "phase4": [1, 5, 9],
                    "verb": [1, 4, 9],
                }[mode],
            )
            self.assertEqual(b.at(11, 0), None)
            if mode == "adaptive":
                self.assertEqual(b.at(11, 5), (4, 4, 2))

    def test_lru(self):
        b = Table()
        for i in range(1, SLOTS + 1):
            b.push(i, 5, 2, "verb", None)
        b.push(1, 6, 2, "verb", None)
        self.assertTrue(b.push(99, 8, 3, "verb", None)[-1])
        self.assertIsNone(b.at(2))
        for i in range(55):
            b.push(1, 5, 5, "phase1", None)
        self.assertIsNone(b.at(1, 1))
        self.assertIsNotNone(b.at(1))

    def test_symbolic(self):
        for m in ["raw", "dictionary", "zlib"]:
            b = Log(128, m)
            seen = []
            for t in range(85):
                e = t, 1 + t % 7, 1 + t % 3
                b.push(*e)
                seen.append(e)
                v = b.entries()
                self.assertEqual(v, seen[-len(v) :])
                self.assertEqual(len(b.data), 128)

    def test_text(self):
        for m in ["raw", "table", "zlib"]:
            b = bytearray(128)
            seen = []
            for t in range(47):
                e = t, "杯子", "take" + str(t % 5)
                append(b, m, e)
                seen.append(e)
                v = decode(bytes(b), m)
                self.assertEqual(v, seen[-len(v) :])
            with self.assertRaises(ValueError):
                append(b, m, (2, "a", "b"))

    def test_rank(self):
        rows = [(30, "cup", "hold"), (60, "cup", "wash"), (90, "plate", "hold")]
        self.assertEqual(retrieve(rows, "washing a cup")["own"], [2, 1, 3])
        self.assertEqual(retrieve([], "x")["latest"], [])

    def test_change(self):
        t = frozenset({fingerprint("cup")})
        b = bytearray(1024)
        self.assertTrue(push(b, "change", 1, "cup", t))
        self.assertFalse(push(b, "change", 900, "cup", t))
        self.assertTrue(push(b, "change", 901, "cup", t))
        self.assertEqual(len(restore(b, "change")), 2)

    def test_delta(self):
        seq = [(t, frozenset({"a", "bc"})) for t in (0, 127, 255, 256, 65535)]
        x = compress(seq)
        self.assertEqual(unpack(len(x).to_bytes(2, "little") + x), seq)
        b = bytearray(1024)
        for t, w in enumerate(["cut", "a", "cut", "wash", "fork", "knife"]):
            ingest(b, "change", t, frozenset({w}))
            b = bytearray(bytes(b))
            self.assertEqual(len(b), 1024)
            self.assertEqual(len(unpack(b)), (t + 1) // 2)
        self.assertEqual([t for t, _ in unpack(b)], [0, 3, 4])
        self.assertIsNone(compress([(0, {str(i) for i in range(256)})]))
