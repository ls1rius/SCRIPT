import unittest
import numpy as np
from script_core.stream_evidence_veto import veto


class VetoTests(unittest.TestCase):
    def setUp(self):
        self.old=list(range(16))
        self.new=list(range(1,17))
        self.ids=list(range(17))
        self.z=np.zeros((17,4))

    def run_veto(self,mode='specific'):
        return veto(self.old,self.new,self.ids,self.z,mode)

    def test_specificity(self):
        self.z[0]=[2,1,0,0]
        self.z[-1]=[3,3,3,3]
        self.assertEqual(self.run_veto()['lost'],[0])
        self.assertFalse(self.run_veto('absolute')['veto'])
        self.assertFalse(self.run_veto('shift')['veto'])
        self.z[1]=self.z[0]
        self.assertFalse(self.run_veto()['veto'])

    def test_tie_threshold_permutation(self):
        self.z[0]=[1,1,1,1]
        self.assertFalse(self.run_veto()['veto'])
        self.z[0,1]=1.5
        self.assertEqual(self.run_veto()['lost'],[1])
        self.z=self.z[:,::-1]
        self.assertEqual(self.run_veto()['lost'],[2])

    def test_binding(self):
        with self.assertRaises(ValueError):
            veto(self.old,self.new,self.ids[::-1],self.z,'specific')
        self.z[1,1]=np.nan
        with self.assertRaises(ValueError):
            self.run_veto()
