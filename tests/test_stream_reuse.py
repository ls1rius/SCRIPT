import unittest
import numpy as np
from script_core.stream_reuse import scan, rank, order_groups,score_pool


class PointerTests(unittest.TestCase):
    def test_order_and_same_stem_embargo(self):
        stems={'u':' Which item?', 'v':'which   ITEM?', 'x':'Where?'}
        self.assertIn(['u','v'],order_groups('k',stems))
        plans={'u':dict(trigger=True,M=list(range(16,32)),witnesses=[[31,1,2.0]]),
               'v':dict(trigger=False),'x':dict(trigger=False)}
        for p,size in [('A',32),('W',17)]:
            rows=dict(scan([['u','v'],['x']],set(range(16)),plans,lambda u,pool:{i:i for i in pool},p))
            self.assertEqual(rows['v']['pool_size'],16)
            self.assertEqual(rows['x']['pool_size'],size)
            self.assertEqual(rows['x']['selected'][0],31)
            self.assertEqual(rows['v']['prior_hits'],[])
            rev=dict(scan([['x'],['v','u']],set(range(16)),plans,lambda u,pool:{i:i for i in pool},p))
            self.assertEqual(rev['x']['prior_hits'],[])

    def test_calibration(self):
        rng=np.random.default_rng(1214)
        keys=rng.normal(size=(32,16))
        text=rng.normal(size=(5,16))
        orig=set(range(1,17))
        keys[0]=keys[2]
        a=score_pool(keys,orig,orig,text)
        b=score_pool(keys,orig,set(range(32)),text)
        np.testing.assert_allclose(list(a.values()),[b[i] for i in sorted(orig)])
        self.assertEqual(b[0],b[2])
        seq=rank(b,orig)
        self.assertLess(seq.index(2),seq.index(0))
