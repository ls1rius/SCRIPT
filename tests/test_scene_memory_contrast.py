import unittest

from script_core import scene_memory_contrast as ct

CAPS = {t: 'C walks around the room' for t in range(180)}
CAPS.update({20: 'C wipes the tiles', 22: 'C wipes the tiles', 50: 'C wipes the tiles with sponge',
             100: 'C paints the wall with brush', 104: 'C paints the wall', 150: 'C holds the brush'})
KEYS = {0, 60, 120}
QUESTION = 'What was c doing in the bathroom?'
OPTIONS = ['C was cleaning the tiles in the bathroom.', 'C was painting the bathroom wall.',
           'C was walking around.', 'C was dancing.', 'C was sleeping.']


class ContrastTest(unittest.TestCase):
    def test_top2(self):
        self.assertEqual(ct.top2([-2, -1, -1, -5, -3]), (1, 2))

    def test_weights_drop_common(self):
        w = ct.weights(['walk', 'tile', 'brush'], ct.caption_words(CAPS))
        self.assertNotIn('walk', w)
        self.assertIn('tile', w)

    def test_option_plan_two_sides(self):
        p = ct.option_plan('q', QUESTION, OPTIONS, [-1, -0.5, -3, -4, -5], CAPS, KEYS)
        self.assertEqual(p['top2'], [1, 0])
        a_secs, b_secs = p['seconds']
        self.assertTrue(set(a_secs) <= {100, 104, 150})          # paint / wall / brush
        self.assertTrue(set(b_secs) <= {20, 22, 50})             # tiles / sponge / clean
        self.assertEqual(p['rule'], 'found')
        self.assertEqual(len(p['random']), len(p['look']))
        self.assertFalse(set(p['look'] + p['random'] + p['uniform']) & KEYS)

    def test_slots_move_to_other_side(self):
        options = ['C was painting the wall with the brush and the roller.', 'C was dancing.', 'x', 'y', 'z']
        caps = {**CAPS, **{t: f'C paints the wall with the brush {t}' for t in (70, 74, 78, 82, 86, 90)}}
        p = ct.option_plan('q', 'What did c do?', options, [-0.1, -1, -3, -4, -5], caps, KEYS)
        self.assertEqual(p['seconds'][1], [])
        self.assertGreater(len(p['seconds'][0]), ct.PER_OPTION)

    def test_nothing_found(self):
        p = ct.phrase_plan('q', 'the hammer', CAPS, KEYS)
        self.assertEqual((p['rule'], p['found'], len(p['look'])), ('not_found_uniform', [], ct.N_LOOK))
        self.assertEqual(ct.looked_block([], CAPS), '')


if __name__ == '__main__':
    unittest.main()
