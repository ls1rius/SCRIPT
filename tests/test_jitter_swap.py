import unittest

from script.read_jitter_swap import select


class JitterSwapTest(unittest.TestCase):
    def test_common_context_and_ties(self):
        times = [i + 0.1 for i in range(192)]
        arms, rank = select(times, [0] * 192, 5, 170)
        self.assertEqual(rank, 5)
        for i in range(4):
            row = arms[f"U{i}"]
            self.assertEqual(row, arms[f"T{i}"])
            self.assertEqual(row[rank], times[169 + i])
            self.assertEqual(row[:rank] + row[rank + 1 :], times[:5] + times[173:183])

    def test_no_future_substitution(self):
        with self.assertRaises(KeyError):
            select(list(range(192)), list(range(192)), 120, 190)

    def test_highest_scores_first_then_chronological(self):
        times = list(range(192))
        arms, rank = select(times, times, 165, 189)
        self.assertEqual(rank, 15)
        self.assertEqual(arms["U0"], times[150:165] + [188])
        self.assertEqual(arms["U3"], times[150:165] + [191])
