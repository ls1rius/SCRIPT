import os
import unittest

import numpy as np

from script_core import scene_memory_kg as kg
from script_core import scene_memory_lavila as lm
from script_core import scene_memory_tkg as tk

CAPS = {0: 'C picks the knife', 1: 'C cuts the onion with the knife', 2: 'C cuts the onion', 3: 'C cuts the onion',
        4: 'C washes the plate', 5: 'C washes the plate', 6: 'C opens the tap', 7: 'C opens the tap',
        8: 'C wipes the table', 9: 'C wipes the table', 10: 'C wipes the table with the knife'}
BOUNDS = [(0, 4), (4, 8), (8, 11)]


class KnowledgeGraphTest(unittest.TestCase):
    def setUp(self):
        self.scenes = lm.build_memory_v2(CAPS, BOUNDS)
        self.t = tk.build_memory_t(CAPS, BOUNDS)

    def test_entity_timeline(self):
        text = kg.render_entity_timeline(BOUNDS, self.t)
        line = [l for l in text.splitlines() if l.startswith('knife:')][0]
        self.assertIn('Scene 1', line)
        self.assertIn('Scene 3', line)
        self.assertIn('onion:', text)

    def test_hierarchy_and_changes(self):
        self.assertEqual(kg.activities(self.scenes), [[0], [1], [2]])
        text = kg.render_hierarchy(BOUNDS, self.scenes, CAPS)
        self.assertTrue(text.startswith('Video overview [0-11s, 3 scenes, 3 activities]'))
        self.assertIn('  Scene 2 [4-8s]', text)
        ch = kg.render_changes(BOUNDS, self.scenes)
        self.assertIn('Scene 1 -> Scene 2 (at 4s): appears: plate', ch)

    def test_verified_drops_lowest_quarter(self):
        img = np.eye(11, 4)[:, :4] + 0.0
        img = np.tile(np.array([[1.0, 0, 0, 0]]), (11, 1))
        txt = np.tile(np.array([[1.0, 0, 0, 0]]), (11, 1))
        txt[3] = [0, 1, 0, 0]; txt[7] = [0.5, 1, 0, 0]
        kept, dropped = kg.verified_captions(CAPS, img, txt)
        self.assertEqual(len(dropped), 3)
        self.assertIn(3, dropped); self.assertIn(7, dropped)
        self.assertEqual(sorted(kept), sorted(set(CAPS) - set(dropped)))

    def test_ppr_prefers_rare_seed_and_falls_back(self):
        t, info = kg.ppr_targets('Why did C use the plate and the tap?', CAPS, BOUNDS, [2])
        self.assertEqual(info['rule'], 'ppr')
        self.assertIn(1, t)
        t, info = kg.ppr_targets('What is the overall purpose?', CAPS, BOUNDS, [2, 0])
        self.assertEqual((t, info['rule']), ([0, 2], 'fallback'))

    @unittest.skipUnless(os.environ.get('NLTK_DATA'), 'needs the private WordNet copy')
    def test_type_lookup(self):
        closures = [kg.type_closure(v) for v in kg.scene_vocab(CAPS, BOUNDS)]
        t, info = kg.type_targets('Which tool did C use?', CAPS, BOUNDS, [1], closures)
        self.assertEqual(info['rule'], 'type')
        self.assertIn(0, t)


if __name__ == '__main__':
    unittest.main()
