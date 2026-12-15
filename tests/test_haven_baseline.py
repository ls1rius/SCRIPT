import unittest
from script.audit_haven_baseline import outcomes, compare, summarize


class BaselineComparison(unittest.TestCase):
    def test_tie_and_missing_scores(self):
        tied=outcomes([1,1,0,0],1)
        self.assertFalse(tied[0])
        self.assertEqual(sum(tied),12)
        for scores in ([1,0], [0,1,2,float('nan')]):
            with self.assertRaises(ValueError):
                outcomes(scores,0)

    def test_pairing_and_reuse(self):
        yes=[True]*24
        no=[False]*24
        rows=[dict(key='one',M=yes,wide=no,visual=no,asr=yes),
              dict(key='two',M=no,wide=yes,visual=yes,asr=yes)]
        result=summarize(rows,['visual','asr'])
        self.assertEqual(result['asr_vs_visual']['net'],1)
        self.assertEqual(result['visual_vs_M']['wins'],1)
        self.assertEqual(result['visual_vs_M']['losses'],1)
        self.assertEqual(result['visual_vs_wide']['net'],0)
        self.assertEqual(result['visual_vs_M']['video_delta'],{'one':-1,'two':1})
        with self.assertRaises(ValueError):
            compare([dict(key='a',M=[],wide=yes)],'M','wide')
