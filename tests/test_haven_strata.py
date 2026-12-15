import unittest
from script.report_haven_stage import stratify


class Strata(unittest.TestCase):
    def setUp(self):
        item=dict(key='a',correct=True,previous=False,gold=1,tie_mean=.5,stop='finish',
                  calls=1,total_tokens=8,final_tokens=8,elapsed=1.,final_seconds=.5,frames=0,actions=0)
        self.rows={'q':item,'other':dict(item,key='b',previous=True)}
        self.history={'q':dict(route=dict(pred=[0]*24),part='replay',types=['one','two']),
                      'other':dict(part='clock',types=['one'])}
        self.controls={'q':dict(key='a',gold=1,pred=dict(M=[0]*24,F=[1]*24,H=[2]*24))}
        self.split=dict(discovery=['a'],reserve=['b'])

    def test_scope(self):
        result=stratify(self.rows,self.history,self.controls,self.split)
        self.assertEqual(result['clock']['n'],1)
        self.assertEqual(result['reserve']['previous'],1)
        self.assertEqual(result['by_type']['one']['n'],2)
        self.assertEqual(result['pilot_controls']['M']['net'],1)
        self.assertEqual(result['pilot_controls']['F']['net'],0)
        self.assertEqual(result['pilot_controls']['H']['n'],1)

    def test_mismatch(self):
        with self.assertRaises(ValueError):
            stratify(self.rows,self.history,self.controls,dict(self.split,reserve=['a']))
        self.controls['q']['pred']['M'][7]=1
        with self.assertRaises(AssertionError):
            stratify(self.rows,self.history,self.controls,self.split)
