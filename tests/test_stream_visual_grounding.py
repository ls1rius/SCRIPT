from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'script'))
from audit_lv_visual_grounding import unit,rank


class VisualGrounding(unittest.TestCase):
    def test_center(self):
        x=np.arange(30,dtype=float).reshape(5,6)**2
        z=unit(x,True)
        np.testing.assert_allclose(z@z.T,np.corrcoef(x))
        with self.assertRaises(ValueError):
            unit(np.ones((2,4)),True)
        with self.assertRaises(ValueError):
            unit(np.array([[1,np.nan]]))

    def test_distinct_and_append(self):
        m=[dict(mention=str(i),clip=i,frames=[dict(ms=10*i,jpeg_sha=str(i))]) for i in range(17)]
        m[0]['frames'].append(m[16]['frames'][0])
        scores=np.zeros(18)
        scores[-1]=1
        base=rank(m,[0,8],{},scores)
        self.assertEqual([v['ms'] for v in base],list(range(0,170,10)))
        after=rank(m,[0,8],{'16':[16,17]},scores)
        self.assertEqual(len(after),17)
        self.assertEqual((after[0]['index'],after[0]['ms'],after[0]['scene']),(17,160,8))
