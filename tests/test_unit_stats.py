import unittest

from script_core import unit_stats as us


def row(i, text, t=None):
    t = i if t is None else t
    return dict(source_id=f'S{i}', text=text, intervals=[[t, t + 1]], source_text='#C ' + text, body_offset=3)


ROWS = [row(0, 'C washes the tray with a sponge'), row(1, 'C washes the trays'), row(2, 'C picks a carrot'),
        row(3, 'C washes the tray', 40), row(4, 'C walks', 41), row(5, 'C walks around', 42)]
FINAL = dict(query_id='q', head='H', prompts=['x  Description: note\nS0@[[0,1]] "a"' + us.END + ' q? tail'])


class Units(unittest.TestCase):
    def test_row_units(self):
        self.assertEqual(us.row_units(ROWS[0]), dict(verb='washes', object='tray'))
        self.assertEqual(us.row_units(ROWS[4])['object'], None)

    def test_support_counts_object_else_verb(self):
        s = us.support(ROWS)
        self.assertEqual((s['S0'], s['S1'], s['S3']), (3, 3, 3))      # plural normalized
        self.assertEqual(s['S2'], 1)
        self.assertEqual((s['S4'], s['S5']), (2, 2))

    def test_singletons(self):
        self.assertEqual(us.singleton_ids(ROWS), ['S2'])


class Summary(unittest.TestCase):
    def test_summary_skips_singletons_and_segments(self):
        lines = us.summary_lines(ROWS)
        self.assertIn('tray×3', lines[0])
        self.assertNotIn('carrot', ' '.join(lines))
        self.assertTrue(any(x.startswith('SUMMARY@[[30,60]]') for x in lines))

    def test_with_lines_only_adds_before_question(self):
        out = us.with_lines(FINAL, ['SUMMARY "a"', 'SUMMARY "b"'])['prompts'][0]
        self.assertIn('S0@[[0,1]] "a"\nSUMMARY "a"\nSUMMARY "b"' + us.END, out)
        self.assertEqual(out.replace('\nSUMMARY "a"\nSUMMARY "b"', ''), FINAL['prompts'][0])
        self.assertIs(us.with_lines(FINAL, []), FINAL)


class Checks(unittest.TestCase):
    def test_discriminating_object(self):
        options = ['C cooks carrots.', 'C cleans trays.', 'C sleeps.', 'C reads.', 'C runs.']
        c = us.option_checks(ROWS, options)
        self.assertEqual([o['object'] for o in c['objects']], ['carrot', 'tray'])      # least supported first
        self.assertEqual(len(c['seconds']), 8)
        self.assertIn(2, c['seconds'])
        self.assertIn('a carrot or a tray', c['detail'])

    def test_none_when_all_or_no_options_name_it(self):
        self.assertIsNone(us.option_checks(ROWS, ['x'] * 5))
        self.assertIsNone(us.option_checks(ROWS, ['the tray and carrot'] * 5))


if __name__ == '__main__':
    unittest.main()
