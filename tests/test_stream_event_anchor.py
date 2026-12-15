import unittest
import numpy as np
from script_core.stream_event_anchor import clause,choose,ARMS


class AnchorTests(unittest.TestCase):
    def test_marker(self):
        self.assertEqual(clause('After they eat, who leaves?')['anchor'],'they eat')
        self.assertEqual(clause('Who left before the singer?')['anchor'],'the singer')
        for text in ('before and after','beforehand','Before lunch what happened?','What before?'):
            self.assertIn('reject',clause(text))

    def test_links(self):
        t=np.arange(330)*1000
        a=np.zeros(330)
        a[[10,69,70,140,220]]=[10,9,8,7,6]
        g=np.zeros(330)
        g[300:308]=50
        g[[9,11,100,101]]=[6,7,8,9]
        for arm in ARMS:
            x=choose(t,g,a,'after',arm)
            self.assertEqual(x['peaks'],[10,70,140,220])
            self.assertEqual(len(set(x['selected'])),16)
            self.assertTrue(set(range(300,308))<=set(x['selected']))
        self.assertEqual(choose(t,g,a,'after','direct')['links'][0]['picked'],100)
        self.assertEqual(choose(t,g,a,'before','direct'),choose(t,g,a,'after','reverse'))
        self.assertEqual(choose(t,g,a,'after','offset')['links'][0]['picked'],26)

    def test_boundary(self):
        z=np.zeros(16)
        x=choose(np.arange(16),z,z,'before','direct')
        self.assertIsNone(x['links'][0]['picked'])
        self.assertEqual(x['selected'],list(range(16)))
        with self.assertRaises(ValueError):
            choose(z,z,z,'before','direct')
