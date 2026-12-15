from fractions import Fraction
import unittest
import numpy as np

from script_core.stream_support import route, support


class EvidenceTests(unittest.TestCase):
    def test_future_suffix_and_exact_time(self):
        times=[Fraction(i) for i in range(5)]
        x=np.array([[0,1],[0,1],[1,1],[1,0],[1,0]],float)
        prefix=route(times[:3],x[:3],[1,0],Fraction(3))
        self.assertEqual(route(times,x,[1,0],Fraction(3)),prefix)
        x[3:]=np.nan
        self.assertEqual(route(times,x,[1,0],Fraction(3)),prefix)
        self.assertEqual(prefix['n'],3)
        self.assertFalse(prefix['full']['missing'])

    def test_missing_support(self):
        r=support([0.4,0.7,0.6,0.1,0.5])
        self.assertTrue(r['missing'])
        self.assertEqual(r['additional'],[1,2])
        self.assertEqual(r['sparse_id'],4)
        self.assertEqual(r['scores']['pair'],0.6)
        self.assertFalse(support([0.3,0.9,0.1])['missing'])

    def test_equal_and_empty(self):
        self.assertEqual(support([0.7])['evidence'],[0])
        self.assertEqual(support([0.4]*10)['evidence'],[0,1])
        with self.assertRaises(ValueError):
            route([Fraction(1)],np.ones((1,2)),[1,1],Fraction(1))


class StatisticalTests(unittest.TestCase):
    def test_exact_test(self):
        import itertools
        from script.report_ovo_gap import flips
        for x in [[.1,-.1],[0,.5,.5],[-1,.5,.25,.1,.2],[.2]*6]:
            brute=[abs(sum(a*b for a,b in zip(x,s))) for s in itertools.product([-1,1],repeat=len(x))]
            self.assertEqual(flips(x),sum(v>=abs(sum(x))-1e-10 for v in brute)/len(brute))
