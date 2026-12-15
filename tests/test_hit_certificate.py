import itertools
import unittest

from script_core.hit_certificate import covers, fill, protect


class CertificateTests(unittest.TestCase):
    def test_against_all_subsets(self):
        n = 7
        for raw in itertools.permutations(range(n), 3):
            for m in range(1, n + 1):
                intervals = [
                    set(range(i, j))
                    for i in range(n)
                    for j in range(i + m, n + 1)
                    if set(range(i, j)).intersection(raw)
                ]
                valid = []
                for k in range(4):
                    for subset in itertools.combinations(raw, k):
                        ok = all(w.intersection(subset) for w in intervals)
                        self.assertEqual(covers(raw, subset, n, m), ok)
                        if ok:
                            valid.append(subset)
                self.assertEqual(protect(raw, n, m), list(valid[0]))

    def test_extremes(self):
        raw = [5, 4, 3, 0, 10]
        self.assertEqual(protect(raw, 11, 1), raw)
        self.assertEqual(protect(raw, 11, 11), [5])
        self.assertEqual(fill([6, 3], [3, 5, 1, 6, 0], 4), [1, 3, 5, 6])
        self.assertFalse(covers([4], [0, 8], 9, 4))

    def test_errors(self):
        with self.assertRaises(ValueError):
            protect([2, 2], 4, 2)
        with self.assertRaises(ValueError):
            protect([4], 4, 2)
        with self.assertRaises(ValueError):
            fill([2], [2], 2)
        with self.assertRaises(ValueError):
            covers([0], [1], 2, 0)
