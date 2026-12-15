import sys
import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))
from check_twin_context_replay import random_tail, signflip


class ReplayStats(unittest.TestCase):
    def test_stratified_counts_include_losses_and_unscored(self):
        groups = [[1, -1, 0, 1], [1, 0, -1]]
        rows = [dict(frames=7+i, net=value, trigger=j<2-i)
                for i, group in enumerate(groups) for j, value in enumerate(group)]
        exact = random_tail(rows)
        counts = Counter(sum(a)+sum(b) for a,b in product(
            combinations(groups[0],2), combinations(groups[1],1)))
        self.assertEqual({k:Fraction(v) for k,v in exact['mass'].items()},
                         {k:Fraction(v,18) for k,v in counts.items()})
        self.assertEqual(exact['net'], 1)
        self.assertAlmostEqual(exact['tail'], sum(v for k,v in counts.items() if k>=1)/18)

    def test_parent_as_unit(self):
        rows = [dict(key=k,trigger=True,net=1) for k in ('a_A','a_B','b_A')]
        rows.append(dict(key='a_A',trigger=False,net=-1))
        self.assertEqual(signflip(rows), .5)
        rows[1]['net'] = -1
        self.assertEqual(signflip(rows), 1.)
