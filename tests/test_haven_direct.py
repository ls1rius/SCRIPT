import json
import unittest

from script.report_haven_direct import decision
from script.run_haven_direct import notes


class DirectReader(unittest.TestCase):
    def test_notes_preserve_evidence_and_end_with_one_question(self):
        q = 'What happens?\nA. first\nB. second'
        payload = dict(question=q, retrieved=[], overview='Unclear', observations=['No visible change'])
        text = '<|im_start|>user\nInstruction\n' + json.dumps(payload) + '<|im_end|>\n<|im_start|>assistant\n'
        prompt = notes(text, q)
        self.assertEqual(prompt.count(q), 1)
        self.assertTrue(prompt.endswith(q))
        self.assertIn('No visible change', prompt)
        with self.assertRaises(ValueError):
            notes(text, 'Different question')

    def test_priority_and_average(self):
        result = decision([1, 3, 3, 0], 'C')
        self.assertEqual(result, dict(answer='B', correct=False, tie_credit=.5))
        self.assertEqual(decision([2]*4, 'A')['tie_credit'], .25)
        self.assertTrue(decision([2, 3, 4, 5], 'D')['correct'])
