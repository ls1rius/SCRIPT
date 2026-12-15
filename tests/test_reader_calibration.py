import unittest

from script_core import reader_calibration as rc

PROMPT = ('Here are a few examples. \nNone \n\n###\n\n Description: obs\nS1@[[1,2]] "C opens a door"\n'
          ' What does C open? \n Options: \n A: a door \n B: a box \n C: a bag \n D: a cup \n E: a pen \n\n###\n\n'
          " The prediction, explanation, confidence is (please response in the format of 'prediction: \n '):")


def scores(evidence, prior, ow_e=None, ow_p=None):
    return dict(letters=dict(evidence=evidence, prior=prior),
                optionwise=dict(evidence=ow_e or evidence, prior=ow_p or prior))


class Prompts(unittest.TestCase):
    def test_option_input_has_one_option_and_keeps_observations(self):
        value = rc.option_input(dict(head='h', prompts=[PROMPT]), 'a box')
        text = value['prompts'][0]
        self.assertIn('C opens a door', text)
        self.assertIn('Proposed answer: a box', text)
        self.assertNotIn('Options', text)
        self.assertNotIn('a bag', text)
        self.assertEqual(value['head'], rc.OPTION_HEAD)

    def test_options_block_must_be_unique(self):
        with self.assertRaises(ValueError):
            rc.option_stem(PROMPT.replace(' Options: \n', ''))
        with self.assertRaises(ValueError):
            rc.option_stem(PROMPT + PROMPT)

    def test_token_checks(self):
        vocab = {'prediction:': [1, 2]}
        encode = lambda s: vocab.get(s) or ([1, 2, 10 + 'ABCDE'.index(s[-1])] if s.startswith('prediction: ') else [7])
        prefix, ids = rc.letter_token_ids(encode)
        self.assertEqual((prefix, ids), ([1, 2], [10, 11, 12, 13, 14]))
        with self.assertRaises(ValueError):
            rc.letter_token_ids(lambda s: [1, 2] if s == 'prediction:' else [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            rc.word_token_ids(lambda s: [1, 2], ['yes'])


class Selection(unittest.TestCase):
    def test_contrast_removes_prior(self):
        # Evidence slightly favours A, but A is also the question-only favourite; C is supported only by evidence.
        e, q = rc.renormalize([2.0, 0.0, 1.8, 0.0, 0.0]), rc.renormalize([3.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(rc.argmax(rc.contrast(e, q, 0.0)), 0)
        self.assertEqual(rc.argmax(rc.contrast(e, q, 0.5)), 2)

    def test_weight_chosen_on_dev_only(self):
        e, q = [2.0, 0.0, 1.8, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0, 0.0]
        s = {'d1': scores(e, q), 'd2': scores(e, q), 'r1': scores(e, q)}
        # Dev gold says C (needs a contrast); rest gold says A. The rest label must not move the choice.
        weight, correct = rc.select_weight(s, 'letters', ['d1', 'd2'], {'d1': 2, 'd2': 2, 'r1': 0})
        self.assertGreater(weight, 0)
        self.assertEqual(correct, 2)
        weight2, _ = rc.select_weight(s, 'letters', ['d1', 'd2'], {'d1': 2, 'd2': 2, 'r1': 2})
        self.assertEqual(weight, weight2)

    def test_ties_pick_smaller_weight(self):
        s = {'d': scores([5.0, 0, 0, 0, 0], [0.0, 0, 0, 0, 0])}
        self.assertEqual(rc.select_weight(s, 'letters', ['d'], {'d': 0}), (0.0, 1))

    def test_evaluate_pairs_against_plain_reader(self):
        e, q = [2.0, 0.0, 1.8, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0, 0.0]
        s = {u: scores(e, q) for u in ('d1', 'd2', 'r1', 'r2')}
        gold = {'d1': 2, 'd2': 2, 'r1': 2, 'r2': 0}
        value = rc.evaluate(s, gold, ['d1', 'd2'], ['r1', 'r2'], archived={u: 0 for u in s})
        self.assertEqual(value['plain']['correct'], 1)
        self.assertEqual(value['plain_vs_archived_reader'], dict(same=4, compared=4, meaning=value['plain_vs_archived_reader']['meaning']))
        rest = value['methods']['letters']['rest']['selected']
        self.assertEqual((rest['correct'], rest['corrected'], rest['regressed']), (1, 1, 1))
        self.assertEqual(value['plain']['errors_matching_question_only'], 3)


if __name__ == '__main__':
    unittest.main()
