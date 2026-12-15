import unittest

from script.audit_absent_context import nearby


class RadiusTest(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(
            nearby((40, 50), [[80], [10], [90], [10]], 30), ("gain", False)
        )
        self.assertEqual(
            nearby((40, 50), [[10], [80], [90], [10]], 30), ("loss", False)
        )
        self.assertEqual(
            nearby((40, 50), [[9], [80], [90], [10]], 30), ("neither", False)
        )
        self.assertEqual(
            nearby((40, 50), [[9], [80], [90], [90]], 30), ("neither", True)
        )

    def test_monotonicity(self):
        self.assertEqual(nearby((40, 50), [[9], [80], [90], [90]], 60), ("both", False))
        with self.assertRaises(ValueError):
            nearby((40, 40), [[9]] * 4, 30)
