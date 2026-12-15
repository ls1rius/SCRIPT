import unittest
from unittest.mock import patch

from script_core import observation_scores as score


def observations(length):
    return [dict(source_id=f'S{i}', text=f'Observation {i}', source_text=f'Observation {i}',
                 intervals=[[i, i + 1]]) for i in range(length)]


class ObservationScores(unittest.TestCase):
    def test_digits_apply_only_to_window_targets(self):
        window, _ = score.windows('What happened?', observations(9))
        result = {f'S{i}': str(i) for i in range(8)}
        self.assertEqual(score.scores(window, result), {f'S{i}': i for i in range(8)})
        for invalid in (dict(result, S0='10'), dict(result, S8='9')):
            with self.assertRaises(ValueError):
                score.scores(window, invalid)
        with self.assertRaises(ValueError):
            score.schema(dict(window, options=['one', 'two']))

    def test_all_ties_match_the_temporally_spread_control(self):
        rows = observations(10)
        control = list(score.temporal_priority(list(range(len(rows)))))
        self.assertEqual(set(control), set(range(len(rows))))
        self.assertEqual(score.rank(rows, {row['source_id']: 5 for row in rows}), control)

    def test_budget_keeps_rank_priority_and_restores_chronology(self):
        rows = observations(4)
        with patch.object(score, 'reader_input', side_effect=lambda original, selected: selected):
            chosen, prompt, count = score.fit_budget(None, rows, [3, 0, 2, 1], 16,
                                                      lambda selected: 10 + 3 * len(selected))
        self.assertEqual([row['source_id'] for row in chosen], ['S0', 'S3'])
        self.assertEqual(prompt, chosen)
        self.assertEqual(count, 16)
