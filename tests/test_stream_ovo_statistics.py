import unittest
from script.report_ovo_reader import test as evaluate


class StatsTests(unittest.TestCase):
    @staticmethod
    def row(video,k,flag,delta):
        return dict(video=video,k=k,trigger=flag,arms={'P':dict(correct=int(delta>0)),
                                                     'S':dict(correct=int(delta<0))})

    def test_fixed_count(self):
        cases=[self.row('a',1,True,1),self.row('a',2,False,-1),self.row('b',1,True,-1)]
        out=evaluate(cases)
        self.assertEqual((out['net'],out['random_net'],out['random_p'],out['p']),(0,0,1,1))
        self.assertEqual(out['movable_strata'],0)

    def test_pair_sign_flip(self):
        cases=[self.row(v,1,i==1,i) for v in 'abcdef' for i in (1,-1)]
        out=evaluate(cases)
        self.assertEqual(out['p'],2/64)
        self.assertEqual(out['ci'],[.5,.5])
        self.assertAlmostEqual(out['random_p'],1/64,delta=.004)
        self.assertEqual(out['effective_strata'],6)
