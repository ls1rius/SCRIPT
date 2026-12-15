import unittest

from script_core import q4_narration_replay as core
from script_core import q4_reader_replay as parent


RECORDS = [(100.2, 'narration_pass_1', 0, '#C C opens the door'), (100.9, 'narration_pass_2', 0, '#C C pushes a door '),
           (130.0, 'narration_pass_1', 1, '#unsure'), (131.5, 'narration_pass_1', 2, '#O A man X sits down'),
           (279.99, 'narration_pass_2', 1, '#C C leaves'), (280.0, 'narration_pass_1', 3, '#C C is outside the clip'),
           (99.9, 'narration_pass_1', 9, '#C C is before the clip')]


class NarrationRows(unittest.TestCase):
    def test_window_passes_and_literal_text(self):
        rows, skipped = core.narration_rows(RECORDS, 100, 280, core.PASSES['human_both'])
        self.assertEqual([r['source_id'] for r in rows], ['H1_0', 'H2_0', 'H1_2', 'H2_1'])
        self.assertEqual([r['intervals'] for r in rows], [[[0, 1]], [[0, 1]], [[31, 32]], [[179, 180]]])
        self.assertEqual(rows[1]['text'], 'C pushes a door ')          # not rewritten, tag removed by offset
        self.assertEqual(rows[2]['text'], 'A man X sits down')
        self.assertEqual(skipped, 1)
        self.assertTrue(all(r['source_text'][r['body_offset']:] == r['text'] for r in rows))

    def test_single_annotator_arms(self):
        first, _ = core.narration_rows(RECORDS, 100, 280, core.PASSES['human_pass1'])
        second, _ = core.narration_rows(RECORDS, 100, 280, core.PASSES['human_pass2'])
        self.assertEqual([r['source_id'] for r in first], ['H1_0', 'H1_2'])
        self.assertEqual([r['source_id'] for r in second], ['H2_0', 'H2_1'])

    def test_rows_reach_the_reader_view_unchanged(self):
        rows, _ = core.narration_rows(RECORDS, 100, 280, core.PASSES['human_pass1'])
        view = parent.q.present(rows, compact=True)
        self.assertIn('H1_0@[[0,1]] "C opens the door"', view)

    def test_overlap_prefers_the_matching_second(self):
        human, _ = core.narration_rows(RECORDS, 100, 280, core.PASSES['human_pass1'])
        machine = [dict(text='C opens a door', intervals=[[0, 1], [5, 6]]), dict(text='C cooks rice', intervals=[[31, 32]])]
        self.assertGreater(core.overlap(human[:1], machine), core.overlap(human[1:], machine))


class Summary(unittest.TestCase):
    def test_pending_not_wrong_and_recovery_counts(self):
        answer = lambda *options: {a: dict(selected_option=o, seconds=1.0) for a, o in zip(core.ARMS, options)}
        results = {'a': answer('1', '1', '1', '0', '0', '0'), 'b': answer('0', '0', '0', '0', '1', '0')}
        gold = {'a': '0', 'b': '0', 'c': '0'}
        meta = {u: {a: dict(rows=1, input_tokens=10) for a in core.ARMS} for u in gold}
        reference = {u: {a: results.get(u, answer(*'000000'))[a]['selected_option'] for a in core.COPIED} for u in gold}
        report = core.summarize(results, ['a', 'b', 'c'], gold, reference, meta)
        self.assertEqual((report['completed'], report['complete']), (2, False))
        self.assertEqual(report['arms']['human_pass1']['correct'], 2)
        self.assertEqual(report['arms']['human_pass1']['vs_full180_time'], dict(corrected=1, regressed=0,
                         p_exact_mcnemar=1.0, answers_changed=1))
        self.assertEqual(report['machine_caption_wrong_both'], dict(count=1, now_correct=dict(human_pass1=1, human_pass2=1, human_both=1)))
        self.assertEqual(report['machine_caption_right_both']['still_correct']['human_pass2'], 0)
        self.assertEqual(report['control_reproduction']['kept_time'], dict(same_as_parent_replay=2, compared=2))


if __name__ == '__main__':
    unittest.main()
