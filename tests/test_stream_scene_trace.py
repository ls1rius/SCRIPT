import json
import unittest

from script_core.stream_scene_trace import windows, reconcile, decode
from script_core.stream_scene_score import events, mentions, score_interval, top_cuts


class TraceTests(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(list(windows(45)), [(0,24),(21,45)])
        self.assertEqual(list(windows(46))[-1], (42,46))
        rows=[dict(span=[0,24],parsed=[0,20,22]),dict(span=[21,26],parsed=[0,2])]
        self.assertEqual(reconcile(rows),[0,20,23])
        rows[-1]['parsed']=None
        self.assertEqual(reconcile(rows),[0,20,22,23,24,25])

    def test_support(self):
        item=dict(frames=[1,3],entity='woman in red',description='may be leaving',uncertain=True)
        r=dict(index=1,raw=json.dumps([item]),frames=[3,11,18],available_after_segment=7,call='b',row=1)
        self.assertIsNone(decode(r['raw'],3))
        m,=mentions('v',r)
        self.assertEqual(m['frames'],[3,18])
        self.assertTrue(m['uncertain'])
        for bad in ([0],[4],[True],[1,1],[3,2],[]):
            self.assertIsNone(events(dict(r,raw=json.dumps([dict(item,frames=bad)]))))

    def test_temporal(self):
        self.assertEqual(top_cuts({1:1,2:1,3:0,4:0},5),[0,1])
        with self.assertRaises(ValueError):
            top_cuts({1:0},3)
        self.assertEqual(score_interval([0,30,60],0,30),dict(contained=1,best_iou=1))
        self.assertEqual(score_interval([0,30,60],20,40),dict(contained=0,best_iou=.25))


class StableBoundaryTests(unittest.TestCase):
    def test_past_decisions_survive_stronger_new_cuts(self):
        from script_core.stream_scene_view import stable_trace
        trace = [dict(span=[lo,hi],signed={i:[i if lo else -i]*2 for i in range(lo+1,hi)})
                 for lo,hi in windows(45)]
        a,b = stable_trace(trace)
        self.assertEqual(a['cuts'],list(range(6)))
        self.assertEqual(b['cuts'],list(range(6))+list(range(39,45)))
