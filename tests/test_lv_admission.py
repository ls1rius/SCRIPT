from unittest import TestCase


class AdmissionTests(TestCase):
    def test_stabbing_against_exhaustive(self):
        from itertools import combinations
        from script.audit_lv_admission import stab

        points = range(5)
        options = [(i, j, str((i, j))) for i in points for j in points if i <= j]
        for group in combinations(options, 4):
            chosen, _ = stab(group)
            optimum = next(
                n
                for n in range(6)
                if any(
                    all(any(i <= p <= j for p in subset) for i, j, _ in group)
                    for subset in combinations(points, n)
                )
            )
            self.assertEqual(len(chosen), optimum)

    def test_label_swap(self):
        from script.report_twin_swapcue import classify

        self.assertEqual(classify(-1, 2), "semantic")
        self.assertEqual(classify(-1, -1), "letter")
        self.assertEqual(classify(0, -2), "tie")
