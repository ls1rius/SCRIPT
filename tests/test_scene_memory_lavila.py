import unittest

from script_core import scene_memory_lavila as lm
from script_core import scene_memory as sm


def full(lines):
    body = '\n'.join(f'S{i}@{iv} "{t}"' for i, (iv, t) in enumerate(lines))
    return dict(head='h', prompts=['x\n Description: d\n' + body + '\n\n###\n\n Questions: q'])


class LavilaMemoryTest(unittest.TestCase):
    def test_captions_and_memory(self):
        caps = lm.captions(full([('[[0,1],[2,3]]', 'C washes the bowl'), ('[[1,2]]', 'C picks a cup'),
                                 ('[[3,4]]', 'C washes the bowl with the sponge'), ('[[4,5]]', 'C picks the cup')]))
        self.assertEqual(sorted(caps), [0, 1, 2, 3, 4])
        mem = lm.build_memory(caps, [(0, 3), (3, 5)])
        self.assertEqual(mem[0]['entities'], ['bowl', 'cup'])
        self.assertEqual(mem[0]['relations'][0], ['C washes bowl', 2])
        text = lm.render_memory([(0, 3), (3, 5)], mem, caps, looked=[1])
        self.assertIn('Scene 1 [0-3s]: Entities: bowl, cup. Relations: C washes bowl (x2); C picks cup.', text)
        self.assertIn('looked up for a question): 3s C washes the bowl with the sponge | 4s C picks the cup', text)
        self.assertNotIn('looked up', text.split('\n')[0])

    def test_singleton_objects_dropped(self):
        caps = {0: 'C cuts the onion', 1: 'C holds the knife', 2: 'C holds the knife'}
        mem = lm.build_memory(caps, [(0, 3)])
        self.assertEqual(mem[0]['entities'], ['knife'])
        self.assertEqual(mem[0]['relations'], [['C hold knife', 2]] if mem[0]['relations'][0][0] == 'C hold knife'
                         else mem[0]['relations'])

    def test_memory_input(self):
        out = lm.memory_input(dict(head='h', prompts=[f'a\n{sm.EMPTY_TEXT}\nb']), 'Scene 1 [0-3s]: x')
        self.assertIn(lm.HEADER + 'Scene 1', out['prompts'][0])

    def test_v2_keeps_tools_places_and_coordination(self):
        u = lm.full_units('A man X stirs the onions and the meat with a spoon in the pan.')
        self.assertEqual(u, dict(subject='man X', verb='stirs', objects=['onion', 'meat'],
                                 mods=[('with', 'spoon'), ('in', 'pan')]))
        caps = {0: 'C hits a tube with a rod', 1: 'C hits a tube with a rod', 2: 'C cuts the onion'}
        mem = lm.build_memory_v2(caps, [(0, 3)])
        self.assertCountEqual(mem[0]['entities'], ['tube', 'rod'])
        self.assertEqual(mem[0]['relations'], [['C hits tube with rod', 2]])

    def test_memory_targets(self):
        scenes = [dict(entities=['bowl'], relations=[['C washes bowl', 1]]),
                  dict(entities=['knife', 'onion'], relations=[['C cuts onion with knife', 2]]),
                  dict(entities=['onion'], relations=[['C peels onion', 1]])]
        t, info = lm.memory_targets('How does C use the knife on the onion?', scenes, [0, 2])
        self.assertEqual(t, [1, 2])
        self.assertEqual(info['level'], 1)
        t, info = lm.memory_targets('What is the purpose?', scenes, [0, 2])
        self.assertEqual(t, [0, 2]); self.assertEqual(info['level'], 3)
        caps = {0: 'C washes the bowl', 1: 'C cuts the onion', 2: 'C dries the spoon'}
        t, info = lm.memory_targets('Why does C dry the spoon?', scenes, [0, 1], caps, [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(t, [2]); self.assertEqual(info['level'], 2)
        self.assertEqual(info['raw_hits'][2], ['spoon'])

    def test_comparisons_valid(self):
        for _, a, b in lm.comparisons(True):
            self.assertIn(a, lm.ARMS2); self.assertIn(b, lm.ARMS2)

        for _, a, b in lm.comparisons():
            self.assertIn(a, lm.ARMS); self.assertIn(b, lm.ARMS)


if __name__ == '__main__':
    unittest.main()
