import unittest

from script_core import scene_memory_lavila as lm
from script_core import scene_memory_tkg as tk

CAPS = {0: 'C picks the knife', 1: 'C cuts the onion with the knife', 2: 'C cuts the onion', 3: 'C cuts the onion',
        4: 'C washes the plate', 5: 'C washes the plate', 6: 'C opens the tap', 7: 'C opens the tap',
        8: 'C wipes the table', 9: 'C wipes the table'}
BOUNDS = [(0, 4), (4, 8), (8, 10)]


class TemporalMemoryTest(unittest.TestCase):
    def setUp(self):
        self.scenes = tk.build_memory_t(CAPS, BOUNDS)

    def test_same_content_as_v2_with_spans(self):
        v2 = lm.build_memory_v2(CAPS, BOUNDS)
        self.assertEqual([dict(entities=s['entities'], relations=s['relations']) for s in self.scenes], v2)
        for s in self.scenes:
            for (_, n), (a, b) in zip(s['relations'], s['spans']):
                self.assertGreaterEqual(b - a + 1, n)

    def test_render_shows_time(self):
        text = tk.render_memory_t(BOUNDS, self.scenes, CAPS, looked=[1])
        self.assertIn('(x2, 4-5s)', text)
        self.assertIn('(0s)', text.split('\n')[0])
        self.assertIn('looked up for a question): 4s C washes the plate', text)

    def targets(self, q, word=(2,)):
        return tk.temporal_targets(q, self.scenes, list(word), CAPS, BOUNDS)

    def test_rules(self):
        self.assertEqual(self.targets('What did C do after washing the plate?')[0], [1, 2])
        t, info = self.targets('What did C do before washing the plate?')
        self.assertEqual((t, info['rule'], info['anchor']), ([0, 1], 'before', 1))
        self.assertEqual(self.targets('What does C do at the beginning of the video?')[0], [0, 1])
        self.assertEqual(self.targets('What is the final task?')[0], [1, 2])
        self.assertEqual(self.targets('How does it differ from the beginning to the end of the video?')[0], [0, 2])
        t, info = self.targets('How did the use of the knife and the table change?')
        self.assertEqual((t, info['rule']), ([0, 2], 'change_entity_span'))
        t, info = self.targets('What is the overall purpose of the video?', word=(2, 0))
        self.assertEqual((t, info['rule']), ([0, 2], 'none'))
        self.assertEqual(self.targets('What did C do after dancing?', word=(1,))[1]['rule'], 'none')


if __name__ == '__main__':
    unittest.main()
