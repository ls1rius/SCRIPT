import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import torch
from model import Qwen
from script_core.videotree_measurement import ObservedModel, call_totals, summarize, write
from script.measure_videotree import owned_process, verify, sha


class Batch(dict):
    def __getattr__(self, key):
        return self[key]

    def to(self, device):
        return self


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        # Deliberately count conversation history on every generation.
        return Batch(input_ids=torch.tensor([[1] * sum(len(m['content']) for m in messages)]))

    def decode(self, tokens, **kwargs):
        return 'prediction: A'


def fake_qa():
    qa = Qwen.__new__(Qwen)
    qa.temperature, qa.max_new_tokens = 0, 1024
    qa.tokenizer = Tokenizer()
    qa.model = Mock(device='cpu')
    qa.model.generate = Mock(side_effect=lambda **kw: torch.cat(
        [kw['input_ids'], torch.tensor([[8, 9, 0]])], dim=1))
    qa.post_process_fn = lambda text: 0
    return qa


class MeasurementTests(unittest.TestCase):
    def test_empty_queue_has_no_means_or_accuracy(self):
        result = summarize({}, ['a'], {'a':0})
        self.assertEqual(result['completed'], 0)
        self.assertFalse(result['complete'])
        for key in ('accuracy', 'mean_input_tokens', 'mean_final_qa_input_tokens', 'mean_depth_seconds'):
            self.assertIsNone(result[key])

    def test_original_forward_output_and_usage_unchanged(self):
        plain = fake_qa()
        expected = plain.forward('system', ['question'])
        observed = ObservedModel(fake_qa())
        self.assertEqual(observed.forward('system', ['question']), expected)
        usage = call_totals(observed.events)
        self.assertEqual(usage['input_tokens'], expected[1]['prompt_tokens'])
        self.assertEqual(usage['output_tokens'], expected[1]['completion_tokens'])
        self.assertEqual(observed.events[0]['generations'][0]['output_ids'], [8, 9, 0])

    def test_parser_failure_and_subsequent_retry_are_both_counted(self):
        qa = fake_qa()
        observed = ObservedModel(qa)
        qa.post_process_fn = Mock(side_effect=[ValueError('bad relevance'), [3]])
        with self.assertRaises(ValueError):
            observed.forward('s', ['first'])
        observed.forward('s', ['first correction'])
        usage = call_totals(observed.events)
        self.assertEqual(usage['forward_calls'], 2)
        self.assertEqual(usage['input_tokens'], 6 + 17)
        self.assertEqual(usage['output_tokens'], 6)
        self.assertEqual(usage['parser_error_calls'], 1)
        self.assertTrue(usage['output_tokens_complete'])

    def test_multi_turn_counts_repeated_history_and_eos(self):
        observed = ObservedModel(fake_qa())
        _, info = observed.forward('s', ['q', 'followup'])
        usage = call_totals(observed.events)
        self.assertEqual(usage['generation_calls'], 2)
        self.assertEqual(usage['input_tokens'], info['prompt_tokens'])
        self.assertEqual(usage['output_tokens'], 6)
        self.assertGreater(usage['input_tokens'], len('s')+len('q')+len('followup'))

    def test_failed_generation_does_not_claim_zero_complete_usage(self):
        observed = ObservedModel(fake_qa())
        observed.original_generate = Mock(side_effect=RuntimeError('OOM'))
        with self.assertRaises(RuntimeError):
            observed.forward('s', ['q'])
        usage = call_totals(observed.events)
        self.assertFalse(usage['output_tokens_complete'])
        self.assertEqual(usage['parser_error_calls'], 0)
        self.assertEqual(usage['input_tokens'], 2)

    def test_raw_retains_exact_prompts_on_parser_failure(self):
        observed = ObservedModel(fake_qa())
        observed.qa.post_process_fn = Mock(side_effect=ValueError('bad parser'))
        with tempfile.TemporaryDirectory() as td:
            observed.begin(td, 'width', None)
            prompts = ['p']
            with self.assertRaises(ValueError):
                observed.forward('s', prompts)
            prompts.append('later correction')
            event = json.loads((Path(td)/'raw_calls/0001.json').read_text())
            self.assertEqual(event['prompts'], ['p'])
            self.assertEqual(event['generations'][0]['raw_text'], 'prediction: A')
            self.assertEqual(event['generations'][0]['output_tokens'], 3)

    def test_pending_not_wrong_and_final_means_use_successful_denominator(self):
        def row(uid, error, tokens):
            stage = dict(processing_seconds=2., input_tokens=tokens, output_tokens=3,
                         forward_seconds=1., generation_seconds=.8)
            return dict(question_id=uid, answer=None if error else '0', error=error,
                stages=dict(width=stage, depth=dict(processing_seconds=.1), **({} if error else {'qa':stage})),
                usage=dict(input_tokens=tokens, output_tokens=3, output_tokens_complete=True),
                processing_seconds=2.1 if error else 4.1, case_wall_seconds=5., parser_fallback=False)
        rows = {'a':row('a', None, 10), 'b':row('b', {'message':'bad relevance'}, 20)}
        result = summarize(rows, ['a','b','c'], {'a':0,'b':1,'c':2})
        self.assertEqual(result['completed'], 2)
        self.assertEqual(result['errors'], 1)
        self.assertEqual(result['accuracy_among_completed'], .5)
        self.assertIsNone(result['accuracy'])
        self.assertEqual(result['mean_input_tokens'], 15)
        self.assertEqual(result['mean_final_qa_input_tokens'], 10)
        self.assertEqual(result['successful_final_qa'], 1)

    def test_frozen_source_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            write(root/'source.json', {'value':1})
            write(root/'frozen_hashes.json', {'source.json':sha(root/'source.json')})
            write(root/'dataset_hashes.json', {})
            write(root/'dataset_hashes.sha256.json', {'sha256':sha(root/'dataset_hashes.json')})
            verify(root)
            write(root/'source.json', {'value':2})
            with self.assertRaisesRegex(ValueError, 'Frozen measurement file changed'):
                verify(root)

    def test_worker_is_stopped_before_outer_resource_is_released(self):
        child = None
        with self.assertRaisesRegex(RuntimeError, 'watchdog'):
            with owned_process([sys.executable, '-c', 'import time; time.sleep(120)']) as child:
                raise RuntimeError('watchdog')
        self.assertIsNotNone(child.poll())


if __name__ == '__main__':
    unittest.main()
