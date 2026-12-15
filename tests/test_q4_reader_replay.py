import json
from pathlib import Path
import tempfile
import unittest

from script_core import q4_reader_replay as core


def source(i, text, sid=None, intervals=None):
    return dict(id=sid or f'S{i}', text='#C ' + text, source_intervals=intervals or [[i, i + 1]],
                source_caption_ids=[f'C{i}'], source_type='caption', source_status='caption_asserted')


def fixture():
    """Ten captions in two scenes. Scene X1 was opened first (archived order is not chronological)."""
    captions = [dict(id=f'C{i}', interval=[i, i + 1], text=f'#C C does step {i % 4}') for i in range(10)]
    archive = dict(captions=captions, scope=[0, 10], scenes=[
        dict(id='X0', interval=[0, 5], caption_ids=[f'C{i}' for i in range(5)], description='a'),
        dict(id='X1', interval=[5, 10], caption_ids=[f'C{i}' for i in range(5, 10)], description='b')])
    sources = [source(i, f'C does step {i % 4}') for i in (5, 6, 7, 8)] + \
              [source(i, f'C does step {i % 4}', sid=f'R_C{i}') for i in (0, 1, 2)]
    labels = {'S5': 'direct', 'S6': 'context', 'S7': 'irrelevant', 'S8': 'context',
              'R_C0': 'context', 'R_C1': 'context', 'R_C2': 'direct'}
    selection = {k: dict(decision=core.r.decision(v)) for k, v in labels.items()}
    certificate = dict(assessment=dict(proposal=dict(choice='A', w0='S6', w1='none', temporal={}), pairs={}))
    return sources, selection, labels, archive, certificate


class ArmTests(unittest.TestCase):
    def setUp(self):
        self.arms = core.build_arms(*fixture())
        self.ids = {k: [r['source_id'] for r in v] for k, v in self.arms.items()}

    def test_control_keeps_archived_order_and_others_are_chronological(self):
        self.assertEqual(self.ids['kept_all'], ['S5', 'S6', 'S8', 'R_C0', 'R_C1', 'R_C2'])
        self.assertEqual(self.ids['kept_time'], ['R_C0', 'R_C1', 'R_C2', 'S5', 'S6', 'S8'])
        self.assertEqual(self.ids['source_time'], ['R_C0', 'R_C1', 'R_C2', 'S5', 'S6', 'S7', 'S8'])

    def test_full_closure_reads_every_caption_once(self):
        self.assertEqual(len(self.arms['full180_time']), 10)
        self.assertEqual([core.start(r) for r in self.arms['full180_time']], list(range(10)))

    def test_direct_and_stride_arms(self):
        self.assertEqual(self.ids['direct_only'], ['R_C2', 'S5'])
        # chronological context rows: R_C0, R_C1, S6, S8 -> every 2nd = R_C0, S6
        self.assertEqual(self.ids['direct_ctx2'], ['R_C0', 'R_C2', 'S5', 'S6'])
        self.assertEqual(self.ids['direct_ctx4'], ['R_C0', 'R_C2', 'S5'])
        self.assertEqual(self.ids['direct_witness'], ['R_C2', 'S5', 'S6'])
        self.assertEqual(self.ids['question_only'], [])

    def test_uniform_arms_match_counts(self):
        self.assertEqual(len(self.arms['uniform_as_kept']), len(self.arms['kept_all']))
        self.assertEqual(len(self.arms['uniform_as_direct_ctx4']), len(self.arms['direct_ctx4']))
        self.assertEqual(core.evenly_spaced(list(range(10)), 5), [1, 3, 5, 7, 9])
        self.assertEqual(core.evenly_spaced(list(range(10)), 0), [])

    def test_dedup_merges_intervals_without_rewriting_text(self):
        rows = self.arms['kept_dedup']
        # steps: R_C0 "step 0", R_C1 "step 1", R_C2 "step 2", S5 "step 1", S6 "step 2", S8 "step 0"
        self.assertEqual([r['source_id'] for r in rows], ['R_C0', 'R_C1', 'R_C2'])
        self.assertEqual(rows[0]['intervals'], [[0, 1], [8, 9]])
        self.assertEqual(rows[1]['merged_source_ids'], ['R_C1', 'S5'])
        for r in rows:
            self.assertEqual(r['source_text'][r['body_offset']:], r['text'])

    def test_literal_text_reaches_the_reader_view(self):
        text = core.q.present(self.arms['kept_time'], compact=True)
        self.assertIn('R_C0@[[0,1]] "C does step 0"', text)
        self.assertIn('No information was retained', core.q.present([], compact=True))

    def test_label_that_contradicts_archived_decision_is_rejected(self):
        sources, selection, labels, archive, certificate = fixture()
        labels['S7'] = 'context'
        with self.assertRaises(ValueError):
            core.build_arms(sources, selection, labels, archive, certificate)

    def test_final_labels_use_last_stage_and_reconsideration(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for stage, verdict in (('0', {'S0': 'direct'}), ('1', {'S0': 'irrelevant', 'S1': 'context'})):
                (run / 'stages' / stage / 'windows').mkdir(parents=True)
                (run / 'stages' / stage / 'windows' / '0.json').write_text(json.dumps(dict(verdict=verdict)))
            (run / 'stages' / '1' / 'reconsider').mkdir()
            (run / 'stages' / '1' / 'reconsider' / '0.json').write_text(json.dumps(dict(verdict={'S0': 'context'})))
            self.assertEqual(core.final_labels(run), {'S0': 'context', 'S1': 'context'})


class ReportTests(unittest.TestCase):
    def test_exact_mcnemar(self):
        self.assertEqual(core.exact_mcnemar(0, 0), 1.0)
        self.assertAlmostEqual(core.exact_mcnemar(22, 19), 0.755, places=3)   # value reported for Q4+ vs VideoTree
        self.assertAlmostEqual(core.exact_mcnemar(5, 0), 0.0625)

    def test_pending_questions_are_not_counted_wrong(self):
        answers = lambda option: {a: dict(selected_option=option, seconds=0.5) for a in core.ARMS}
        results = {'q1': answers('1')}
        results['q1']['direct_only'] = dict(selected_option='0', seconds=0.1)
        meta = {u: {a: dict(rows=3, input_tokens=100) for a in core.ARMS} for u in ('q1', 'q2')}
        meta['q1']['question_only']['rows'] = 0
        value = core.summarize(results, ['q1', 'q2'], {'q1': 1, 'q2': 0}, {'q1': '1', 'q2': '0'}, meta)
        self.assertEqual((value['planned'], value['completed'], value['complete']), (2, 1, False))
        self.assertEqual(value['arms']['kept_time']['correct'], 1)
        self.assertEqual(value['arms']['direct_only']['vs_kept_time'],
                         dict(corrected=0, regressed=1, p_exact_mcnemar=1.0, answers_changed=1))
        self.assertEqual(value['control_reproduction']['same_as_archived'], 1)
        self.assertEqual(value['arms']['question_only']['empty_inputs'], 1)


if __name__ == '__main__':
    unittest.main()
