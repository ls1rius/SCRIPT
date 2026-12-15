import unittest
from script_core.twin_timecue import cue, plans


class TimeTest(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(
            [
                cue(q)
                for q in (
                    "Beginning before",
                    "Second earlier",
                    "first shot",
                    "beforehand",
                    "BEFORE",
                    "end",
                )
            ],
            list("OTOLEL"),
        )

    def test_order(self):
        p = plans([(i, i, 0, 1 << 32) for i in reversed(range(8))])
        self.assertEqual(p, dict(O=[7, 6], T=[3, 2], E=[7, 6], L=[7, 6], U=[6, 2]))
