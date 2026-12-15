import unittest

from script.report_haven_navigation import measure, summarize


class Navigation(unittest.TestCase):
    def test_intervals(self):
        clips=[dict(times=[1,29]),dict(times=[32,36])]
        idx={'s':dict(span=[0,1]),'t':dict(span=[1,2])}
        none=measure(dict(frames=[]),[dict(id='s')],idx,clips,(30,32))
        self.assertFalse(none['initial_clip'])
        self.assertFalse(none['stored'])
        self.assertIsNone(none['visual_hit'])
        hit=measure(dict(frames=[31,32]),[dict(id='t')],idx,clips,(31,32))
        self.assertTrue(hit['initial_clip'])
        self.assertFalse(hit['initial_sample'])
        self.assertTrue(hit['visual_hit'])
        late=measure(dict(frames=[34]),[dict(id='s')],idx,clips,(32,34))
        self.assertTrue(late['stored'])
        self.assertFalse(late['visual_hit'])

    def test_paired_direction(self):
        a=dict(correct=True,tie=.5)
        b=dict(correct=False,tie=0.)
        r=summarize([dict(M=b,text=a,tools=b),dict(M=b,text=b,tools=a)])
        self.assertEqual(r['tools_text'],dict(gains=1,losses=1,net=0))
        self.assertEqual(r['tools_M']['net'],1)
        self.assertEqual(r['tools']['tie_mean'],.5)
