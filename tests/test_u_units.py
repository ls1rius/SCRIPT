import unittest

from script_core import u_units as u


def row(i, text):
    return dict(source_id=f'S{i}', text=text, source_text='#C ' + text, intervals=[[i, i + 1]], body_offset=3)


ROWS = [row(0, 'C takes the spoon from her left hand with her right hand.'), row(1, 'man X picks up a card'),
        row(2, 'C turns on the tap'), row(3, 'C walks')]


class Split(unittest.TestCase):
    def test_units_are_literal_and_lossless(self):
        parts = u.units(ROWS[0])
        self.assertEqual([(p['role'], p['text']) for p in parts], [('subject', 'C'), ('action', 'takes'),
            ('object', 'the spoon'), ('modifier', 'from her left hand'), ('modifier', 'with her right hand.')])
        for r in ROWS:
            self.assertEqual(''.join(r['text'][p['start']:p['end']] for p in u.units(r)), r['text'])

    def test_named_subject_particle_and_bare_verb(self):
        self.assertEqual([p['text'] for p in u.units(ROWS[1])], ['man X', 'picks up', 'a card'])
        self.assertEqual([p['text'] for p in u.units(ROWS[2])], ['C', 'turns on', 'the tap'])
        self.assertEqual([p['role'] for p in u.units(ROWS[3])], ['subject', 'action'])


class Decisions(unittest.TestCase):
    def setUp(self):
        self.labels = {'S0': ['drop', 'keep', 'drop', 'drop', 'keep'], 'S1': ['drop'] * 3, 'S2': ['keep'] * 3, 'S3': ['drop', 'keep']}
        self.decisions = u.decide(ROWS, self.labels)

    def test_skeleton_kept_when_any_unit_kept_and_all_drop_removes_sentence(self):
        self.assertEqual(self.decisions['S0']['keep'], [True, True, True, False, True])
        self.assertEqual(self.decisions['S0']['overrides'], 2)
        self.assertEqual(self.decisions['S1']['keep'], [False] * 3)
        rows = u.pruned_rows(ROWS, self.decisions)
        self.assertEqual([r['source_id'] for r in rows], ['S0', 'S2', 'S3'])
        self.assertEqual(rows[0]['text'], 'C takes the spoon with her right hand.')
        self.assertEqual(rows[1]['text'], ROWS[2]['text'])

    def test_random_control_matches_counts(self):
        control = u.matched_random(ROWS, self.decisions, 'seed')
        self.assertEqual(sum(not any(d['keep']) for d in control.values()), 1)
        kept = [d for d in control.values() if any(d['keep'])]
        self.assertLessEqual(sum(not f for d in kept for f in d['keep']), 1)
        self.assertEqual(control, u.matched_random(ROWS, self.decisions, 'seed'))

    def test_requests_cover_every_unit_once_and_schema_lists_them(self):
        requests = u.requests('What does C do?', ROWS)
        ids = [p['id'] for r in requests for o in r['observations'] for p in o['units']]
        self.assertEqual(len(ids), sum(len(u.units(r)) for r in ROWS))
        self.assertEqual(set(u.schema(requests[0])['properties']), set(p['id'] for o in requests[0]['observations'] for p in o['units']))
        with self.assertRaises(ValueError):
            u.decide(ROWS, dict(self.labels, S0=['keep']))


if __name__ == '__main__':
    unittest.main()


class Reference(unittest.TestCase):
    def test_reference_rows_follow_the_window_and_switch_the_prompt(self):
        guide = [dict(text='C grabs a spoon', intervals=[[0, 1]]), dict(text='C leaves', intervals=[[90, 91]])]
        requests = u.requests('What does C do?', ROWS, guide)
        self.assertEqual([r['text'] for r in requests[0]['reference']], ['C grabs a spoon'])
        self.assertIn('reference descriptions', u.messages(requests[0])[0]['content'])
        self.assertNotIn('reference', u.requests('What does C do?', ROWS)[0])
        u.schema(requests[0])
