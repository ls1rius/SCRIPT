import unittest

from script.run_equal_ties import choose, tied


class TieTests(unittest.TestCase):
    def test_only_original_ties(self):
        # Highest recomputed logit is outside the original tied set.
        self.assertEqual(tied([0, 1, 0, 1]), [1, 3])
        self.assertEqual(choose([0, 1, 0, 1], [4, 1, 0, 2]), 3)
        self.assertEqual(choose([0, 1, 0, 1], [4, 1, 0, 1]), 1)

    def test_reject_invalid(self):
        self.assertRaises(ValueError, tied, [0, 0, 0, float("nan")])
        self.assertRaises(ValueError, choose, [0, 0, 0, 0], [1])
