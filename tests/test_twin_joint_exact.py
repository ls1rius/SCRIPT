from script.audit_twin_joint import exact_max, joint
import unittest


class Exact(unittest.TestCase):
    def test_equal_opposites(self):
        self.assertEqual(exact_max([1, 2], [0.4, 0.3]), {0, 1})
        self.assertEqual(exact_max([1, 3, 5], [10, 6, 2]), {0, 1, 2})

    def test_asymmetric(self):
        self.assertEqual(exact_max([1, 3, 2], [1, 2, 2]), {1})
        self.assertEqual(exact_max([1, 1, 1], [1, 3, 2]), {1})
        self.assertEqual(exact_max([0.25, 0.25], [3.0, 3.0]), {0, 1})

    def test_shared_priority(self):
        self.assertEqual(joint([{0, 1}, {0, 1}], [0, 1]), 0)
        self.assertEqual(joint([{0, 1}, {1}], [0, 1]), 0.5)
