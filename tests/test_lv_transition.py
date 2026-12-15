import unittest, json
from script_core.lv_mixed import Mixed, BOOK, HEAD, PACKED, pos, META, HEADER
from script_core.lv_transition import trace
from script_core.lv_journal import update


class ChangeTest(unittest.TestCase):
    def test_versions(self):
        book = (
            json.dumps(dict(fields={k: ["null", "a", "b"] for k in "abcde"}))
            .encode()
            .ljust(BOOK, b"\0")
        )
        s = Mixed("source", book)
        prior = None
        for i, value in enumerate([1, 1, 1, 2, 2, 2, 0, 0, 1, 1, 1, 2, 2]):
            raw = (1, 1, value, 1, 1)
            state, reset = update(prior, raw, 201 if i == 10 else 0)
            prior = (i, *raw, *state, 0, reset)
            PACKED.pack_into(
                s.log, pos(i), i, *[(a << 4) | b for a, b in zip(raw, state)], 0, reset
            )
            s.slot(i)[:4] = i.to_bytes(4, "little")
            HEADER.pack_into(s.slot(i), 4, i, 1)
        HEAD.pack_into(s.log, 0, b"MIX1", b"source", 13, b"")
        META.pack_into(s.images, 0, True, 13, 0, 0)
        r = trace(s, "c", 4, images=True)
        self.assertEqual(r["old"]["image"]["pair"], [1, 2])
        self.assertEqual(r["new"]["image"]["ordinal"], 4)
        self.assertEqual(r["old"]["invalidated_at"], 4)
        self.assertEqual(
            trace(s, "c", 4, retrospective=True)["new"]["image"]["ordinal"], 5
        )
        self.assertEqual(trace(s, "c", 7)["cause"], "withdrawn")
        self.assertEqual(trace(s, "c", 10)["cause"], "reset")
        with self.assertRaises(ValueError):
            trace(s, "c", 3)
        with self.assertRaises(LookupError):
            trace(s, "c", 0)
        for j in (3, 4, 5):
            s.slot(j)[:4] = (100 + j).to_bytes(4, "little")
        self.assertEqual(
            trace(s, "c", 4, retrospective=True)["new"]["status"], "missing_image"
        )
