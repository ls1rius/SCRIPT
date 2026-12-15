import unittest

from script_core import query_rewrite as qr
from script_core import observation_scores as score
from script_core.o_batch_generation import validate_packet, messages_for

Q = 'What was the primary purpose of the cup of water in this video?'
OPTIONS = ['To drink from it.', 'To clean the paintbrush.', 'To water a plant.', 'To mix paint.', 'To cool tea.']


def packet(condition, value, operation=qr.OPERATION):
    scope = dict(question_id='q1', condition=condition)
    return dict(scope=scope, operation=operation, items=[dict(source_id='R0', scope=scope, request=value)])


class QueryRewrite(unittest.TestCase):
    def test_question_only_request_has_no_options(self):
        value = qr.request(Q, [3])
        qr.validate_request('rewrite_question_only', value)
        self.assertNotIn('options', value)
        with self.assertRaises(ValueError):
            qr.validate_request('rewrite_with_options', value)

    def test_options_request_rejected_in_question_only_condition(self):
        value = qr.request(Q, [3, 1], OPTIONS)
        qr.validate_request('rewrite_with_options', value)
        self.assertEqual(value['categories'], ['tool/object use', 'purpose/summary'])
        with self.assertRaises(ValueError):
            qr.validate_request('rewrite_question_only', value)
        with self.assertRaises(ValueError):
            validate_packet(packet('rewrite_question_only', value))

    def test_packet_and_messages(self):
        value = qr.request(Q, [3])
        rows, operation = validate_packet(packet('rewrite_question_only', value))
        self.assertEqual((operation, len(rows)), (qr.OPERATION, 1))
        msgs, schema, _, aliases = messages_for(qr.OPERATION, value)
        self.assertEqual(msgs[0]['content'], qr.PROMPT)
        self.assertNotIn('options', msgs[1]['content'])
        self.assertEqual((schema['required'], aliases), (['focus'], {}))

    def test_focus_validation(self):
        self.assertEqual(qr.focus({'focus': ' the cup and the brush '}), 'the cup and the brush')
        for bad in ({'focus': '   '}, {'focus': 'x' * (qr.MAX_CHARS + 1)}, {'focus': 'a', 'extra': 'b'}):
            with self.assertRaises(ValueError):
                qr.focus(bad)

    def test_option_leak_counts_words_only_in_options(self):
        leak = qr.option_leak(Q, OPTIONS, 'Look for the cup of water and whether C dips a paintbrush in it.')
        self.assertEqual(leak['words'], ['paintbrush'])
        self.assertEqual(qr.option_leak(Q, OPTIONS, 'Look for every use of the cup of water.')['count'], 0)

    def test_scoring_windows_accept_rewrite_and_conditions(self):
        rows = [dict(source_id=f'S{i}', text=t, source_text=t, intervals=[[i, i + 1]])
                for i, t in enumerate(['C dips the brush in the cup.', 'A clock is green.'])]
        windows = score.windows(qr.scoring_question(Q, 'Look for uses of the cup.'), rows)
        self.assertTrue(windows[0]['question'].endswith('Search focus: Look for uses of the cup.'))
        for condition in (*qr.CONDITIONS, 'original_question_only'):
            validate_packet(packet(condition, windows[0], operation=score.OPERATION))
        with self.assertRaises(ValueError):
            validate_packet(packet('evidence_audit_with_options', windows[0], operation=score.OPERATION))

    def test_categories_cover_all_500(self):
        cats = qr.load_categories()
        self.assertEqual(len(cats), 500)
        self.assertTrue(all(v and set(v) <= set(qr.CATEGORIES) for v in cats.values()))


if __name__ == '__main__':
    unittest.main()
