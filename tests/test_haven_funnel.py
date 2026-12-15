import unittest
from script.audit_haven_funnel import trace, transitions, hit


class Funnel(unittest.TestCase):
    def test_exclusive_misses_and_backfill(self):
        clips = [dict(times=[t,t+1]) for t in range(0,10,2)]
        route = dict(order=list(range(5)),initial=[0,2,4,6],fill=[8])
        p = dict(key='k', M=[1,2], F=[0,2,4,6,8], H=[0,2,4,6,8],routes=dict(F=route,H=route))
        for t,stage in [(0,'hit'),(1,'within_clip'),(8,'backfill_hit'),(9,'ranking'),(10,'sampling')]:
            row = trace(clips,p,{'key':'k','interval':[t,t+1],'20':[t] if t<10 else []})
            self.assertEqual(row['H'],stage)
            self.assertEqual(hit(row['F']),t in (0,8))
            self.assertEqual(hit(row['M']),t==1)
        self.assertEqual(trace(clips,p,None)['M'],'missing')

    def test_transitions(self):
        items = [('hit','hit'),('hit','ranking'),('within_clip','backfill_hit'),
                 ('ranking','within_clip'),('missing','missing')]
        rows = {i:dict(stage=dict(H=h,F=f),changed=dict(HF=i!=0),
                       credits=dict(H=24,F=24 if i==0 else 12),first=dict(H=True,F=i==0))
                for i,(h,f) in enumerate(items)}
        result = transitions(rows,'H','F')
        self.assertEqual(set(result),{'both','added','lost','neither','missing'})
        self.assertEqual(result['lost']['tie_net'],0.5)
        self.assertEqual(result['both']['changed'],0)
        self.assertEqual(result['added']['wins'],1)
