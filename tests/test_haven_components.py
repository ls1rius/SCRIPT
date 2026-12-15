import unittest
import numpy as np
from script.audit_haven_components import variants
from script_core.qwen_hierarchy import rank_memory,select_views


class ComponentTest(unittest.TestCase):
    def test_singletons_and_entity_change(self):
        clips = [dict(summary='x',times=list(range(i*4,i*4+4)),entities=[]) for i in range(5)]
        clips[4]['entities']=['blue hat']
        memory = dict(clips=clips,scenes=[dict(span=[i,i+1]) for i in range(5)])
        vec = np.array([[x,(1-x*x)**.5] for x in (.4,.35,.3,.2,.1,1)],dtype=np.float32)
        ranks = rank_memory(memory,vec,np.array([1,0],dtype=np.float32))
        sim = {i:float(i) for i in range(20)}
        routes = {k:select_views(clips,ranks[k],sim) for k in 'FH'}
        plan = dict(ranks=ranks,candidates=list(sim.items()),routes=routes,
                    F=routes['F']['times'],H=routes['H']['times'])
        result = variants(clips,plan)
        self.assertEqual(result['entity_only'],result['H'])
        self.assertNotEqual(result['H'],result['F'])
        self.assertEqual(result['scene_only'],result['F'])
        ranks['H'][0]=1.5
        with self.assertRaises(ValueError):
            variants(clips,plan)
