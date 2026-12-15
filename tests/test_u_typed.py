import unittest

from script_core import u_units as u

EXTRACTED = dict(extraction_status='extracted',
    actions=[dict(actor='C', verb='puts', roles=dict(patient='the onion', destination='into the pot', body_part='with her left hand')),
             dict(actor='C', verb='looks', roles=dict(location='at the window'))],
    attributes=[dict(entity='onion', property='color', value='red')], states=[], relations=[], changes=[], results=[], event_links=[])
TEXT = 'C puts the onion into the pot with her left hand and looks at the window.'


def row(i, text):
    return dict(source_id=f'S{i}', text=text, source_text=text, intervals=[[i, i + 1]])


class Typed(unittest.TestCase):
    def test_units_and_fallback(self):
        units = u.typed_units(TEXT, EXTRACTED)
        self.assertEqual([x['role'] for x in units], ['subject', 'action', 'object', 'destination', 'body_part',
                                                      'subject', 'action', 'location', 'attribute'])
        self.assertEqual(u.typed_units('C waits.', None), [dict(role='sentence', text='C waits.', group='s')])

    def test_requests_schema_prompt(self):
        rows = [row(0, TEXT), row(1, 'C waits.')]
        lists = {'S0': u.typed_units(TEXT, EXTRACTED), 'S1': u.typed_units('C waits.', None)}
        requests = u.typed_requests('What does C cook?', rows, lists)
        self.assertEqual(sum(len(o['units']) for r in requests for o in r['observations']), 10)
        self.assertEqual(requests[0]['observations'][0]['sentence'], TEXT)
        self.assertEqual(len(u.schema(requests[0])['properties']), 10)
        self.assertIn('typed units', u.messages(requests[0])[0]['content'])

    def test_decide_dependency_and_render(self):
        rows = [row(0, TEXT)]
        lists = {'S0': u.typed_units(TEXT, EXTRACTED)}
        labels = {'S0': ['drop', 'drop', 'drop', 'keep', 'drop', 'drop', 'drop', 'drop', 'drop']}
        d = u.typed_decide(rows, lists, labels)
        self.assertEqual(d['S0']['keep'], [True, True, True, True, False, False, False, False, False])
        self.assertEqual(d['S0']['overrides'], 3)
        out = u.typed_rows(rows, lists, d)
        self.assertEqual(out[0]['text'], 'C puts the onion into the pot')
        none = u.typed_decide(rows, lists, {'S0': ['drop'] * 9})
        self.assertEqual(u.typed_rows(rows, lists, none), [])

    def test_random_matches_counts(self):
        rows = [row(i, TEXT) for i in range(6)]
        lists = {r['source_id']: u.typed_units(TEXT, EXTRACTED) for r in rows}
        labels = {r['source_id']: (['keep'] * 4 + ['drop'] * 5) if i % 2 else ['drop'] * 9 for i, r in enumerate(rows)}
        d = u.typed_decide(rows, lists, labels)
        rnd = u.typed_random(rows, lists, d, 'seed')
        dropped = lambda x: sum(not any(v['keep']) for v in x.values())
        self.assertEqual(dropped(rnd), dropped(d))
        inner = lambda x: sum(not f for v in x.values() if any(v['keep']) for f in v['keep'])
        self.assertEqual(inner(rnd), inner(d))


if __name__ == '__main__':
    unittest.main()
