import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'script'))
from report_twin_pair_support import policies,randomize


class PairSupport(unittest.TestCase):
    def test_conflicting_support(self):
        s=[[1,.45,.45,0],[1,1,1,1]]
        r=policies(s,[[0,1],[2,3]])
        self.assertEqual(r['actions']['minimum'],'Y')
        self.assertEqual(r['actions']['mean'],'X')
        self.assertEqual(r['actions']['maximum'],'X')
        self.assertEqual(r['actions']['generic'],'X')
        v=policies(s,[[2,3],[0,1]])
        self.assertEqual(v['pairs']['X'],[1,2])
        self.assertEqual(v['actions']['minimum'],'X')
        self.assertEqual(v['actions']['mean'],'Y')

    def test_no_support(self):
        for x in ([[1,2],[1,2]],[[0,0,float('nan'),0],[1,2,3,4]]):
            with self.assertRaises(ValueError):
                policies(x,[[0,1],[2,3]])
        with self.assertRaises(ValueError):
            policies(np.ones((2,4)),[[0,1],[1,2]])

    def test_randomization(self):
        mask=np.array([[0,1],[0,0],[0,1]],bool)
        swaps=np.array([[1,1],[1,1],[1,0]],bool)
        r,p=randomize(mask,swaps)
        self.assertFalse(r[~mask].any())
        self.assertEqual(r.sum(),1)
        np.testing.assert_equal(p,[0,.5])
        np.testing.assert_equal(r,randomize(mask,swaps)[0])
