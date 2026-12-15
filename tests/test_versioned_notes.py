import unittest
from script_core.versioned_notes import VersionedNotes, ROOM, HEADER, SMALL
import hashlib


def slot(i, flip=False):
    return (HEADER.pack(i * 1000, 1) + b"x").ljust(ROOM, b"\0") + bytes(
        [129 if flip else 127]
    ) * (SMALL - ROOM)


class TestNotes(unittest.TestCase):
    def test_conflicts(self):
        x = VersionedNotes("one", 4096)
        for i, s in enumerate(["sitting", "seated", "standing", "holding phone"]):
            x.push(slot(i), ("stage", "man", s, ""))
        x = VersionedNotes.restore(bytes(x.state))
        self.assertEqual([r["superseded_by"] for r in x.history()], [2, 2, None, None])
        self.assertEqual(x.latest("man", 1)["posture"], "sitting")
        self.assertIsNone(x.latest("man", 1)["superseded_by"])
        self.assertEqual(
            x.relationships("holding")[0]["candidate_relation"],
            ("man", "holding", "phone"),
        )
        x.push(slot(4), ("stage", "man, woman", "holding phone", ""))
        self.assertFalse(x.latest("man")["active_at_snapshot"])
        self.assertEqual(len(x.relationships("holding")), 1)
        self.assertIsNone(x.history()[-1]["local_episode"])

    def test_unlinked(self):
        x = VersionedNotes("two", 4096)
        note = ("stage", "person", "singing", "")
        for i in [0, 2, 48, 49]:
            x.push(slot(i, flip=i == 49), note)
        self.assertEqual([r["local_episode"] for r in x.history()], [0, 0, 2, 3])
        with self.assertRaises(ValueError):
            x.push(slot(49), note)

    def test_evicted(self):
        x = VersionedNotes("three", 512)
        for i in range(192):
            x.push(
                slot(i),
                (
                    "room",
                    "woman",
                    "reading",
                    hashlib.sha256(str(i).encode()).hexdigest(),
                ),
            )
        x = VersionedNotes.restore(bytes(x.state))
        with self.assertRaises(LookupError):
            x.history(as_of=0)
        self.assertTrue(x.latest("woman")["episode_origin_expired"])
        self.assertTrue(any(not r["image_live"] for r in x.history()))
        self.assertTrue(x.evidence(191) is None)
        self.assertEqual(x.evidence(0), slot(0))

    def test_uncertain_agent(self):
        x = VersionedNotes("four", 4096)
        for i, (s, a) in enumerate(
            [
                ("drum set", "playing drums"),
                ("couple eating", "holding food"),
                ("man", "holding object"),
                ("female gymnast", "standing on balance beam"),
            ]
        ):
            x.push(slot(i), ("room", s, a, ""))
        self.assertEqual(
            [v["candidate_relation"] for v in x.history()],
            [None, None, None, ("female gymnast", "standing on", "balance beam")],
        )

    def test_multiple_unseparated_people(self):
        for phrase in ("man woman", "woman child", "man in suit woman"):
            x = VersionedNotes("multi", 4096)
            for i in range(2):
                x.push(slot(i), ("stage", phrase, "holding book", ""))
            for f in x.history():
                self.assertIsNone(f["local_episode"])
                self.assertIsNone(f["candidate_relation"])
