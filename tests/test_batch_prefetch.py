import unittest

from script.prefetch_long_batch import select_next


class BatchTest(unittest.TestCase):
    def test_matching_batch(self):
        counts = {"a": 43, "d": 55, "b": 9, "c": 71, "p": 20}
        self.assertEqual(select_next(counts, [["p"]]), ["a", "b", "c"])
        self.assertEqual(select_next(counts, [["p"], ["a", "b", "c"]]), ["d"])
        self.assertEqual(select_next(counts, [["p"], ["a", "b", "c"], ["d"]]), [])

    def test_bad_batches(self):
        for v in [[["a", "a"]], [["a"], ["a"]], [["b"]]]:
            with self.assertRaises(ValueError):
                select_next({"a": 20}, v)
