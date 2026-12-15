import json
import tempfile
import unittest
from pathlib import Path

from script_core import u_units as u
from script_core import u_unit_scores as us
from script_core.o_batch_generation import validate_packet, messages_for
from script_core.schemas import validate_output


def row(i, text):
    return dict(source_id=f'S{i}', text=text, source_text='#C ' + text, intervals=[[i, i + 1]], body_offset=3)


ROWS = [row(0, 'C takes the spoon from her left hand with her right hand.'), row(1, 'man X picks up a card'),
        row(2, 'C turns on the tap'), row(3, 'C walks')]
SCORES = {'S0': [0, 7, 2, 1, 5], 'S1': [0, 1, 2], 'S2': [4, 4, 4], 'S3': [3, 0]}


class Schema(unittest.TestCase):
    def test_every_unit_gets_one_digit_and_units_match_u_units(self):
        requests = us.requests('What does C do?', ROWS)
        self.assertEqual(requests, u.requests('What does C do?', ROWS))
        schema = us.schema(requests[0])
        ids = [x['id'] for o in requests[0]['observations'] for x in o['units']]
        self.assertEqual(set(schema['properties']), set(ids))
        validate_output({i: '9' for i in ids}, schema)
        for bad in ({i: 'keep' for i in ids}, {i: '10' for i in ids}, {i: '3' for i in ids[:-1]}):
            with self.assertRaises(Exception):
                validate_output(bad, schema)
        self.assertEqual(us.validate_verdict(requests[0], {i: '3' for i in ids}), {i: 3 for i in ids})
        with self.assertRaises(ValueError):
            us.schema(dict(requests[0], reference=[]))

    def test_messages_carry_question_and_units_but_no_options(self):
        request = us.requests('What does C do?', ROWS)[0]
        system, user = us.messages(request)
        self.assertIn('9: decisive', system['content'])
        self.assertEqual(json.loads(user['content']), request)
        self.assertNotIn('options', json.loads(user['content']))


class Decisions(unittest.TestCase):
    def test_threshold_keeps_scored_units_plus_skeleton(self):
        d = us.decide(ROWS, SCORES, 5)
        self.assertEqual(d['S0']['keep'], [True, True, True, False, True])
        self.assertEqual(d['S0']['overrides'], 2)
        self.assertEqual(d['S1']['keep'], [False] * 3)
        self.assertEqual(d['S2']['keep'], [False] * 3)
        self.assertEqual([r['source_id'] for r in u.pruned_rows(ROWS, d)], ['S0'])

    def test_threshold_zero_keeps_everything_and_rows_are_monotone(self):
        all_ = us.decide(ROWS, SCORES, 0)
        self.assertTrue(all(all(v['keep']) for v in all_.values()))
        self.assertEqual([r['text'] for r in u.pruned_rows(ROWS, all_)], [r['text'] for r in ROWS])
        kept = [sum(sum(v['keep']) for v in us.decide(ROWS, SCORES, t).values()) for t in range(10)]
        self.assertEqual(kept, sorted(kept, reverse=True))

    def test_invalid_scores_rejected(self):
        with self.assertRaises(ValueError):
            us.decide(ROWS, dict(SCORES, S3=[3, 10]), 4)
        with self.assertRaises(ValueError):
            us.decide(ROWS, dict(SCORES, S3=[3]), 4)

    def test_random_control_matches_counts_per_threshold(self):
        from script.run_u_score_replay import decisions_for, ARMS
        d = decisions_for(ROWS, SCORES, 'q')
        self.assertEqual(set(d), set(ARMS))
        for t in us.THRESHOLDS:
            s, r = d[f'score_{t}'], d[f'random_{t}']
            self.assertEqual(sum(not any(v['keep']) for v in s.values()), sum(not any(v['keep']) for v in r.values()))
        self.assertEqual(d, decisions_for(ROWS, SCORES, 'q'))


class Batch(unittest.TestCase):
    def packet(self, condition='original_question_only', question='What does C do?'):
        scope = dict(question_id='q', condition=condition)
        requests = us.requests(question, ROWS)
        return dict(scope=scope, operation=us.OPERATION,
                    items=[dict(source_id=f'W{i}', scope=dict(scope), request=r) for i, r in enumerate(requests)])

    def test_batch_accepts_scores_and_rejects_wrong_scope(self):
        rows, operation = validate_packet(self.packet())
        self.assertEqual(operation, 'u_score')
        messages, schema, _, aliases = messages_for(operation, rows[0]['request'])
        self.assertEqual(messages, us.messages(rows[0]['request']))
        self.assertEqual(aliases, {})
        with self.assertRaises(ValueError):
            validate_packet(self.packet(condition='evidence_audit_with_options'))
        bad = self.packet()
        bad['items'][0]['scope'] = dict(question_id='other', condition='original_question_only')
        with self.assertRaises(ValueError):
            validate_packet(bad)


class PerUnitPrompt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained('/mnt/ssd2/hli/work/checkpoints/Qwen/Qwen2.5-VL-7B-Instruct')

    def test_split_prompt_equals_joint_tokenization_and_digits_are_single_tokens(self):
        request = us.requests('What does C do?', ROWS)[0]
        prefix, suffixes, digits = us.prompt_parts(self.tok, request)
        self.assertEqual(list(suffixes), us.unit_ids(request))
        self.assertEqual([self.tok.decode([d]) for d in digits], list(us.DIGITS))
        for uid, suffix in suffixes.items():
            joint = self.tok.apply_chat_template([dict(role='system', content=us.UNIT_PROMPT), dict(role='user',
                content=json.dumps(request, ensure_ascii=False) + us.TARGET_LABEL + ' ' + uid)], tokenize=True,
                add_generation_prompt=True) + self.tok.encode(us.ANSWER_PREFIX, add_special_tokens=False)
            self.assertEqual(prefix + suffix, joint)
        self.assertNotIn('options', self.tok.decode(prefix))
        self.assertIn('Score ONLY the target unit', us.UNIT_PROMPT)
        self.assertNotIn('every unit ID', us.UNIT_PROMPT)

    def test_argmax_digit_breaks_ties_to_lower(self):
        self.assertEqual(us.argmax_digit([-1.0] * 10), 0)
        self.assertEqual(us.argmax_digit([-3, -2, -1, -1, -5, -5, -5, -5, -5, -5]), 2)


class Report(unittest.TestCase):
    def test_threshold_chosen_on_dev_only(self):
        from script import run_u_score_replay as r
        from script_core.q4_reader_replay import atomic_write as write
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ids = [f'q{i}' for i in range(6)]
            write(out / 'cohort.json', ids)
            write(out / 'cohorts.json', dict(dev=ids[:4], rest=ids[4:]))
            write(out / 'evaluation_only.json', {x: 0 for x in ids})
            write(out / 'reference.json', {x: '1' for x in ids})
            write(out / 'reference_tokens.json', {x: dict(input_tokens=100, rows=10) for x in ids})
            for x in ids:
                for a in r.ARMS:
                    good = a == 'score_3' if x in ids[:4] else a == 'score_7'
                    write(out / 'runs' / x / (a + '.json'), dict(selected_option='0' if good else '2', input_tokens=50, rows=5, kept_units=9))
                write(out / 'runs' / x / 'result.json', dict(judge_seconds=1, judge_input_tokens=2, judge_forwards=3, units=9,
                      reader_seconds=1, reader_calls=19, histogram={str(s): 1 for s in range(10)}))
            value = r.report([out])
            report = json.loads((out / 'report.json').read_text())
            self.assertEqual(value['selected_threshold'], 3)
            self.assertEqual(report['paired']['selected_score_vs_random']['rest']['correct'], 0)
            self.assertEqual(report['paired']['selected_score_vs_random']['dev']['corrected'], 4)
            self.assertFalse(report['primary_met'])
            self.assertEqual(report['arms']['kept_time']['correct']['all'], 0)


if __name__ == '__main__':
    unittest.main()
