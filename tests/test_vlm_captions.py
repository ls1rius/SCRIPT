import unittest

from script_core import vlm_captions as vc
from script_core import q4_reader_replay as core


class VlmCaptionTests(unittest.TestCase):
    def test_windows_cover_clip(self):
        w = vc.windows()
        self.assertEqual(len(w), 18)
        self.assertEqual(w[0], [0, 2, 4, 6, 8])
        self.assertEqual(w[-1], [170, 172, 174, 176, 178])

    def test_parse_formats_and_clamp(self):
        text = '12: C picks up a knife.\n- [14s] - C cuts the onion.\n30: C walks away.\nC looks around.\n\n'
        got = vc.parse(text, [10, 12, 14, 16, 18])
        self.assertEqual(got[0], (12, 'C picks up a knife.', True))
        self.assertEqual(got[1], (14, 'C cuts the onion.', True))
        self.assertEqual(got[2], (19, 'C walks away.', 'clamped'))
        self.assertEqual(got[3], (10, 'C looks around.', False))

    def test_rows_chronological_and_unchanged(self):
        rows, counts = vc.rows_of([([10, 12, 14, 16, 18], '16: C opens a drawer.\n12: C holds a cup.'),
                                   ([0, 2, 4, 6, 8], '2: C enters the kitchen.'), ([20, 22, 24, 26, 28], '')])
        self.assertEqual([r['intervals'][0][0] for r in rows], [2, 12, 16])
        self.assertEqual(counts, dict(lines=3, parsed=3, clamped=0, unparsed=0, empty_windows=1))
        vc.check_rows(rows)
        self.assertEqual(len({r['source_id'] for r in rows}), 3)

    def test_prompt_has_no_question_slot(self):
        self.assertNotIn('{', vc.PROMPT)
        self.assertNotIn('option', vc.PROMPT.lower())


if __name__ == '__main__':
    unittest.main()
