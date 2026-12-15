import unittest

import numpy as np

from script_core import frame_seg as fg
from script_core import scene_memory as sm
from tests.test_frame_seg import blocks


class SceneMemoryTest(unittest.TestCase):
    def test_online_segments_find_blocks_and_are_causal(self):
        x = fg.normalize(blocks([60, 30, 90], dim=8))
        b = sm.online_segments(x, 0.9, max_len=999)
        self.assertEqual([s for s, _ in b], [0, 60, 90])
        self.assertTrue(all(e - s <= sm.MAX_LEN for s, e in sm.online_segments(x, 0.9)))
        self.assertEqual(b[-1][1], 180)
        # causal: the segmentation of a prefix is the prefix of the segmentation (before its last scene)
        prefix = sm.online_segments(x[:100], 0.9, max_len=999)
        self.assertEqual(prefix[:2], b[:2])

    def test_min_len_and_last_merge(self):
        x = fg.normalize(blocks([88, 90, 2], dim=8))
        b = sm.online_segments(x, 0.9, max_len=999)
        self.assertTrue(all(e - s >= sm.MIN_LEN for s, e in b))
        self.assertEqual(b[-1], (88, 180))

    def test_choose_tau_and_f1(self):
        xs = [fg.normalize(blocks([30] * 6, dim=8))]
        r = sm.choose_tau(xs, [6])
        self.assertEqual(r['dev_mean_k'], 6)
        a = [(0, 30), (30, 60), (60, 180)]
        self.assertEqual(sm.boundary_f1(a, [(0, 31), (31, 61), (61, 180)]), 1.0)
        self.assertEqual(sm.boundary_f1(a, [(0, 100), (100, 180)]), 0.0)

    def test_online_uniform(self):
        kept = sm.online_uniform()
        self.assertEqual(kept, list(range(0, 180, 8)))
        self.assertLessEqual(len(sm.online_uniform(cap=16)), 16)

    def test_parse_and_render_memory(self):
        text = 'Summary: C washes a bowl at the sink.\nEntities: C, bowl, sponge , sink\n' \
               'Relations: C | scrubs | bowl; C | holds | sponge; bowl on sink'
        m = sm.parse_memory(text)
        self.assertEqual(m['entities'], ['C', 'bowl', 'sponge', 'sink'])
        self.assertEqual(m['relations'][0], ['C', 'scrubs', 'bowl'])
        self.assertEqual(m['relations'][2], ['bowl on sink'])
        line = sm.render_memory([(0, 12)], [m], {0: ['C rinses the bowl']})
        self.assertIn('Scene 1 [0-12s]: C washes a bowl at the sink.', line)
        self.assertIn('C scrubs bowl; C holds sponge; bowl on sink', line)
        self.assertIn('Re-looked in this scene for an earlier question: C rinses the bowl.', line)
        self.assertFalse(sm.parse_memory('garbage')['parsed']['summary'])

    def test_memory_input_replaces_empty_line_once(self):
        final = dict(head='h', prompts=[f'a\n{sm.EMPTY_TEXT}\nb'])
        out = sm.memory_input(final, 'Scene 1 [0-3s]: x.')
        self.assertIn('Scene 1 [0-3s]: x.', out['prompts'][0])
        self.assertNotIn(sm.EMPTY_TEXT, out['prompts'][0])
        self.assertEqual(final['prompts'][0], f'a\n{sm.EMPTY_TEXT}\nb')
        with self.assertRaises(ValueError):
            sm.memory_input(dict(head='h', prompts=['nothing']), 'x')

    def test_observation_and_targets(self):
        self.assertEqual(sm.parse_observation('1. C holds a knife\n- nothing relevant\n\n* C cuts'),
                         ['C holds a knife', 'C cuts'])
        bounds = [(0, 30), (30, 60), (60, 90), (90, 180)]
        sim = np.zeros(180); sim[45] = 1; sim[100] = .9; sim[10] = .1
        self.assertEqual(sm.target_scenes(sim, bounds), [1, 3])
        c = sm.control_scenes('abc', bounds)
        self.assertEqual(c, sm.control_scenes('abc', bounds))
        self.assertEqual(len(c), 2)
        r = sm.relook_seconds(bounds, [1], keys={45})
        self.assertEqual(len(r[1]), 4)
        self.assertNotIn(45, r[1])
        self.assertTrue(all(30 <= t < 60 for t in r[1]))

    def test_comparisons_valid(self):
        for _, a, b in sm.comparisons():
            self.assertIn(a, sm.ARMS); self.assertIn(b, sm.ARMS)


if __name__ == '__main__':
    unittest.main()
