import unittest
from script.prepare_ovo_reader import select
from script_core.stream_support import support


def policy(sim):
    return select(dict(n=len(sim),similarities=sim,full=support(sim)))


class ReaderTests(unittest.TestCase):
    def test_short(self):
        r=policy([0.1])
        self.assertFalse(r['trigger'])
        self.assertEqual(r['aliases']['G'],'S')
        self.assertEqual(r['views']['P'],[0])
        r=policy([.1,.9,.8])
        self.assertTrue(r['trigger'])
        self.assertEqual(r['views']['P'],[1])

    def test_peak(self):
        r=policy([.1,.9,0,.2,.3,.7,.6,.2,.3])
        self.assertTrue(r['trigger'])
        self.assertEqual(r['views']['P'],[1,5,6])
        self.assertEqual(r['views']['S'],[0,4,8])
        self.assertEqual(r['aliases']['G'],'D')

    def test_ties(self):
        r=policy([1]*20)
        self.assertFalse(r['trigger'])
        self.assertEqual(r['views']['P'],[0,1,2,3])
        self.assertEqual(r['views']['S'],[0,4,8,12])
