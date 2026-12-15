import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from script.run_haven_direct50 import encode, rank, paired


class DirectBudget(unittest.TestCase):
    def test_stable_cutoff_and_time_order(self):
        times = list(range(60))
        scores = np.zeros(60)
        scores[-1] = 1
        wide, old = rank(times, scores)
        self.assertEqual(old, times[:15]+[59])
        self.assertEqual(wide, times[:49]+[59])
        for bad in (scores[:-1], np.full(60, np.nan)):
            with self.assertRaises(ValueError):
                rank(times, bad)

    @patch('script.run_haven_direct.matched_frame', side_effect=lambda b: np.array([b]))
    def test_prompt_matches_actual_images(self, _):
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                return str(sum(x['type']=='image' for x in messages[1]['content']))

            def __call__(self, text, images, **kwargs):
                assert int(text[0]) == len(images)
                return SimpleNamespace(input_ids=np.array([[0]]))

        row = dict(times=list(range(50)), question='q', prompt='q', control_times=list(range(16)))
        for control, size in [(True,16),(False,50)]:
            x, _ = encode(Processor(), row['times'], row, control)
            self.assertEqual(len(x['hashes']),size)
        del row['control_times']
        row['times'] = row['times'][:16]
        x, _ = encode(Processor(), row['times'], row, True)
        self.assertEqual(x['times'],row['times'])

    def test_paired_count(self):
        self.assertEqual(paired([dict(delta=i) for i in (0,1,-1,1)]),
                         dict(n=4,wins=2,losses=1,net=1))
