import unittest
from script.report_haven_modalities import paired,summarize


class TestPairedAudio(unittest.TestCase):
    def test_missing_tracks_keep_common_denominator(self):
        a=dict(gold=1,correct=False,key='x',reused=False,tie_mean=0,final_tokens=5,total_tokens=8,final_seconds=3)
        visual={'1':a,'2':dict(a,key='y')}
        asr={'1':dict(a,reused=True),'2':dict(visual['2'],correct=True,final_seconds=4,tie_mean=1)}
        tracks={'x':dict(state='no audio track'),'y':dict(state='transcribed')}
        result=summarize(list(paired(visual,asr,tracks).values()))
        self.assertEqual((result['n'],result['net'],result['wins']),(2,1,1))
        self.assertEqual(result['asr']['seconds'],4)
        self.assertEqual(result['asr']['timed'],1)
        asr['1']['correct']=True
        with self.assertRaises(ValueError):
            paired(visual,asr,tracks)
