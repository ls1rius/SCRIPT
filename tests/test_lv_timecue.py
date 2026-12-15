import unittest
from script_core.lv_timecue import route


class TestCue(unittest.TestCase):
    def test_route(self):
        for q, expected in [
            ("Which is first?", ("relative", 1)),
            ("At the END of the film, which actor is first?", ("absolute", 2)),
            ("video starts and video ends", ("conflict", 0)),
            ("opening the lid", ("other", 0)),
            ("beforehand", ("other", 0)),
            ("after the opening scene", ("absolute", 1)),
        ]:
            self.assertEqual(route(q), expected)
