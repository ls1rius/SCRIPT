import unittest
import numpy as np

from script_core.haven_query import SpeechSearch
from script.run_haven_dense_speech import augment
from script.report_haven_dense_speech import summary


class DenseSpeechTest(unittest.TestCase):
    def test_same_question_ties_and_provenance(self):
        chunks = [dict(text=str(i),start=i,end=i+1,speaker=None) for i in range(4)]
        data = dict(key='x',state='transcribed',chunks=chunks)
        encode = lambda texts: np.ones((len(texts),2))
        lookup = SpeechSearch(encode,video='x',speech=data)
        records = lookup.dialogue('q')
        self.assertEqual([x['chunk'] for x in records['selected']],[0,1,2])
        self.assertEqual(len(records['ranking']),4)
        row = dict(times=[1,2],question='q')
        self.assertEqual(augment(row,None)['prompt'],'q')
        self.assertEqual(augment(row,records)['times'],row['times'])
        with self.assertRaises(AssertionError):
            augment(row,lookup.dialogue('other'))
        with self.assertRaises(ValueError):
            SpeechSearch(encode,video='other',speech=data)

    def test_reuse_counted_only_in_accuracy(self):
        right = dict(correct=True,tokens=10,tie_credit=1)
        wrong = dict(correct=False,tokens=12,tie_credit=0)
        report = summary([dict(M=right,av=right,seconds=None),dict(M=right,av=wrong,seconds=2)])
        self.assertEqual(report['net'],-1)
        self.assertEqual(report['av']['correct'],1)
        self.assertEqual(report['seconds'],2)
        self.assertEqual(report['timed'],1)

class AuditRoundtrip(unittest.TestCase):
    def test_normalized_pairs_still_check_rank_and_score(self):
        import json
        from script.report_haven_dense_speech import check_plan
        job=dict(question='q')
        dialogue=dict(query='q',ranking=[(2,.75),(0,.5)],selected=[])
        row=json.loads(json.dumps(augment(job,dialogue)))
        check_plan(row,job,dialogue)
        row['dialogue']['ranking'].reverse()
        with self.assertRaises(ValueError):
            check_plan(row,job,dialogue)
        row['dialogue']['ranking'].reverse()
        row['dialogue']['ranking'][1][1]+=.0000001
        with self.assertRaises(ValueError):
            check_plan(row,job,dialogue)
