import unittest
import numpy as np
from script.report_twin_relation import decide
from script.run_twin_relation import ARMS,requests


class RelationTests(unittest.TestCase):
    def test_binding(self):
        plan={'k':dict(stem='target',links=[[2,3],[0,1]])}
        seq=list(requests(plan))
        self.assertEqual(len(seq),12)
        self.assertEqual([r['indices'] for r in seq[::2]],[[2,3],[0,1],[2,1],[0,3],[2,3],[0,1]])
        self.assertEqual([r['reverse'] for r in seq],[False,True]*6)

    def test_reverse_mapping(self):
        a=np.zeros((2,2,4))
        a[0,0,2]=a[0,1,1]=10
        a[1,0,1]=a[1,1,2]=10
        raw=dict(linked=a,crossed=a[::-1],relevance=a)
        x=decide(raw)
        self.assertEqual(x['actions']['linked'],'Y')
        self.assertEqual(x['actions']['crossed'],'X')
        self.assertEqual(x['actions']['inverse'],'X')
        self.assertGreater(x['probs']['linked'][1][1],.99)
        self.assertEqual(decide({k:np.zeros_like(a) for k in ARMS})['actions']['linked'],'X')
