import unittest

from script_core import scene_memory_look as lk

CAPS = {t: 'C walks around' for t in range(180)}
CAPS.update({10: 'C picks the screwdriver', 11: 'C holds the screwdriver', 40: 'C tightens the screw with the screwdriver',
             90: 'C drops the screwdriver', 120: 'C cuts the onion'})
KEYS = {0, 11, 60, 120}


class LookTest(unittest.TestCase):
    def test_found(self):
        p = lk.plan('q1', 'the screwdriver', CAPS, KEYS)
        self.assertEqual(p['rule'], 'found')
        self.assertEqual(p['found'], [10, 40, 90])          # 11 is a keyframe
        self.assertEqual(len(p['random']), 3)
        self.assertEqual(len(p['uniform']), 3)
        self.assertFalse(set(p['random'] + p['uniform']) & KEYS)

    def test_ranking_and_gap(self):
        caps = {**CAPS, 20: 'C tightens the screw with the screwdriver', 21: 'C tightens the screw', 22: 'C screwdriver'}
        found, hits = lk.found_seconds(lk.phrase_words('tighten screw screwdriver'), caps, KEYS)
        self.assertIn(20, found)
        self.assertNotIn(21, found)                          # within 2 s of 20

    def test_generic_phrase_spreads(self):
        found, hits = lk.found_seconds(lk.phrase_words('C walks around'), CAPS, KEYS)
        self.assertEqual(len(found), lk.N_LOOK)
        self.assertGreater(hits, 150)
        self.assertLess(found[0], 30)
        self.assertGreater(found[-1], 150)                   # not crowded at the clip start

    def test_not_found(self):
        p = lk.plan('q1', 'the hammer', CAPS, KEYS)
        self.assertEqual((p['rule'], p['found']), ('not_found_uniform', []))
        self.assertEqual(len(p['look']), lk.N_LOOK)
        self.assertEqual(p['look'], p['uniform'])
        self.assertEqual(lk.found_block('the hammer', [], CAPS), '')

    def test_random_is_seeded(self):
        self.assertEqual(lk.random_seconds('a', KEYS, 8), lk.random_seconds('a', KEYS, 8))
        self.assertNotEqual(lk.random_seconds('a', KEYS, 8), lk.random_seconds('b', KEYS, 8))

    def test_phrase_and_block(self):
        self.assertEqual(lk.clean_phrase('"C cuts the onion."\nbecause'), 'C cuts the onion')
        b = lk.found_block('onion', [120], CAPS)
        self.assertIn('120s C cuts the onion', b)


if __name__ == '__main__':
    unittest.main()
