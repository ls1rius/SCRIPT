import unittest
import numpy as np
from script.audit_haven_visual_scenes import select,routes


class VisualSceneTests(unittest.TestCase):
    def test_anchor_included_in_long_and_short_windows(self):
        for lo,hi in ((0,1),(0,299),(270,300),(49,81)):
            for i in range(lo,hi):
                x=select(list(range(300)),i,(lo,hi))
                self.assertIn(i,x['frames'])
                self.assertEqual(len(set(x['frames'])),50)
                self.assertLessEqual(x['actual'][0],lo)
                self.assertGreaterEqual(x['actual'][1],hi)

    def test_boundary_uses_next_scene(self):
        data=dict(times=list(range(150)),observed=[2,50,80],visual=[0,50,150],grid=[0,75,150])
        scores=np.zeros(150)
        scores[50]=1
        scores[52]=2
        result=routes(data,scores)
        self.assertEqual(result['anchor'],50)
        self.assertEqual(result['arms']['visual']['span'],[50,150])
        self.assertEqual(result['arms']['matched']['actual'],[0,100])
