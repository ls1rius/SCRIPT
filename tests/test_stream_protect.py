import unittest
import numpy as np

from script.stream_protect import variants


class ProtectionTests(unittest.TestCase):
    def test_targets(self):
        base=list(range(16))
        x=np.eye(17)
        x[16]=x[5]
        ts=np.arange(17)*10.
        ts[16]=141.
        metrics,v=variants(base,16,dict(enumerate(range(16))),ts,x)
        self.assertEqual(v,dict(rank=0,visual=5,temporal=14))
        self.assertEqual(metrics[5]['visual_partner'],16)
        self.assertEqual(metrics[14]['temporal_partner'],16)

    def test_ties(self):
        base=list(range(16))
        metrics,v=variants(base,16,{i:0 for i in base},np.arange(17.),np.eye(17))
        self.assertEqual(set(v.values()),{15})
        with self.assertRaises(ValueError):
            variants(base,1,{},np.arange(17.),np.eye(17))
