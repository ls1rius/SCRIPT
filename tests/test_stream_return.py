import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'script'))
from verify_twin_geometry import geometry
from replay_twin_cut import decide
from write_twin_return import route
from script_core.stream_coverage import gaps


class ReturnEvidence(unittest.TestCase):
    def test_similarity_requires_coverage(self):
        p=np.array([[5,5],[25,25],[140,90],[158,95],[240,160],[250,167]],float)
        self.assertTrue(geometry(p,p+5)['support'])
        self.assertFalse(geometry(p,p/10)['support'])
        self.assertFalse(geometry(p[:5],p[:5]+5)['support'])
        self.assertFalse(geometry(p,p[::-1].copy())['support'])

    def test_native_before_and_after(self):
        q=np.array([20,20,20,20,255,255,255],dtype=np.uint8)[:,None,None]
        z=decide(q)
        self.assertEqual(z['ticks']['pre'],3)
        self.assertEqual(z['ticks']['post'],4)
        self.assertEqual(decide(q[::-1])['ticks']['pre'],2)
        self.assertEqual(decide(q*0)['ticks']['confident'],0)

    def test_return_boundaries(self):
        x=np.array([20]*4+[240]*7+[20]*4,dtype=np.uint8)[:,None,None,None]
        z=route(x)
        self.assertEqual(z['choices']['both'],[4,10])
        self.assertEqual(z['choices']['outer'],[3,11])
        self.assertTrue(all(i<j<len(x) for i,j in z['choices'].values()))
        self.assertEqual(route(x[:6])['choices']['both'],[1,4])

    def test_replacement(self):
        v=np.array([[1,0],[1,0],[0,1]])
        res=gaps([0,1],[1,2],[0,1,2],v,'visual')
        self.assertFalse(res['veto'])
        self.assertEqual(res['removed'],[[0,1,0.]])
        self.assertTrue(gaps([1,2],[0,1],[0,1,2],v,'visual')['veto'])
        self.assertTrue(gaps([1,2],[0,1],[0,1,2],v,'time')['veto'])
        with self.assertRaises(ValueError):
            gaps([0,1],[1,2],[0,1,2],v*0,'visual')
