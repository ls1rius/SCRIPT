import unittest

from script_core.clock_route import retrieve


class ClockRouteTest(unittest.TestCase):
    def test_skip_similarity(self):
        self.assertEqual(retrieve("when", list(range(16)), None), list(range(16)))
        self.assertEqual(retrieve("at 0:00", list(range(64)), None), list(range(16)))
        self.assertEqual(
            retrieve("0:40 to 0:50", list(range(64)), None), list(range(37, 53))
        )

    def test_ties(self):
        self.assertEqual(
            retrieve("what", list(range(64)), lambda: [1] * 64), list(range(16))
        )

    def test_no_options(self):
        with self.assertRaises(ValueError):
            retrieve("how (A) 0:10", list(range(64)), None)
