import unittest
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'script'))
from audit_twin_correspondence import relation,choose


class Correspondence(unittest.TestCase):
    def test_missing(self):
        a=(np.zeros((9,9),np.uint8),np.empty((0,2)),np.empty((0,128),np.float32))
        self.assertFalse(relation(a,a)['support'])

    def test_coverage_and_tie(self):
        g=np.zeros((9,9),np.uint8)
        pts=np.array([[0,0],[1,0],[3,3],[4,3],[6,6],[7,6]])
        desc=np.eye(6,dtype=np.float32)
        a=(g,pts,desc)
        b=(g,pts*0,desc)
        c=(g,pts,desc*0)
        yes=relation(a,a)
        no=relation(a,b)
        self.assertTrue(yes['support'])
        self.assertFalse(no['support'])
        self.assertFalse(relation(a,c)['pairs'])
        self.assertEqual(choose([yes,no]),'Y')
        for pair in ([yes,yes],[no,no],[no,yes]):
            self.assertEqual(choose(pair),'X')
