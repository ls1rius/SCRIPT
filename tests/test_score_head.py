import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core import observation_scores as score
from script_core import score_head as sh

VLM = '/mnt/ssd2/hli/work/checkpoints/Qwen/Qwen2.5-VL-7B-Instruct'


class ScoreHeadTest(unittest.TestCase):
    def captions(self):
        caps = ['#C C opens the door'] * 12 + ['#C C picks a cup '] * 3 + ['#unsure'] + ['#C C drinks water'] * 164
        return caps

    def test_rows_merge_inside_blocks_only(self):
        rows = sh.training_rows(self.captions())
        door = [r for r in rows if r['text'] == 'C opens the door']
        self.assertEqual([r['intervals'] for r in door], [[[s, s + 1] for s in range(10)], [[10, 11], [11, 12]]])
        self.assertTrue(all(len({a // 10 for a, _ in r['intervals']}) == 1 for r in rows))
        self.assertNotIn(15, {a for r in rows for a, _ in r['intervals']})        # tag-only caption skipped
        self.assertEqual(sorted(r['intervals'][0][0] for r in rows), [r['intervals'][0][0] for r in rows])
        for r in rows:
            self.assertEqual(r['source_text'][r['body_offset']:], r['text'])

    def test_ablation_removes_exactly_one_block(self):
        rows = sh.training_rows(self.captions())
        sets = sh.ablation_sets(rows)
        self.assertEqual(sorted(sets), list(range(18)))
        for b, kept in sets.items():
            self.assertEqual({r['source_id'] for r in rows} - {r['source_id'] for r in kept},
                             {r['source_id'] for r in rows if sh.block_of(r) == b})
        self.assertEqual(sh.drops(-0.5, {0: -2.0, 1: -0.1}), {0: 1.5, 1: -0.4})

    def test_categories(self):
        self.assertEqual(sh.choose_categories({1: 0.3, 2: -1, 3: 2, 4: -0.1, 5: -2}), [1, 3])
        self.assertEqual(sh.choose_categories({1: -0.3, 2: -1, 3: -2, 4: -0.1, 5: -2}), [4])
        m = sh.category_messages('What does C do?', 3)
        self.assertNotIn('Options', m['prompts'][0])

    def test_reader_original_matches_builder(self):
        from script.controlled_memory_io import START, END
        o = sh.reader_original('x', 'HEAD', 'Q?', list('abcde'))
        self.assertIn(START + 'placeholder' + END + ' Q? \n Options: \n A: a \n', o['prompts'][0])
        with self.assertRaises(ValueError):
            sh.reader_original('x', 'HEAD', 'Q?', list('abcd'))

    def test_spans_cover_each_target_once_with_real_tokenizer(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(VLM, local_files_only=True)
        rows = sh.training_rows(self.captions())
        windows = sh.scoring_windows('What does C drink?', 'Look for "drinks" — and cups.', rows)
        seen = []
        for w in windows:
            messages = score.messages(w)
            user = messages[1]['content']
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            self.assertEqual(enc['input_ids'], tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            spans = sh.target_spans(user, w)
            ranges = sh.token_ranges(enc['offset_mapping'], text.index(user), spans)
            for sid, idx in ranges.items():
                piece = tok.decode([enc['input_ids'][i] for i in idx])
                obs = next(o for o in w['observations'] if o['source_id'] == sid)
                self.assertIn(obs['text'], piece)
                self.assertNotIn('"context"', piece)
            all_idx = [i for idx in ranges.values() for i in idx]
            self.assertEqual(len(all_idx), len(set(all_idx)))
            seen += list(ranges)
        self.assertEqual(sorted(seen), sorted(r['source_id'] for r in rows))

    def test_listwise_loss_prefers_target_order(self):
        import torch
        targets = {0: 2.0, 1: 0.0, 2: -1.0}
        blocks = [0, 0, 1, 2]
        good = torch.tensor([3.0, 3.0, 0.0, -3.0], requires_grad=True)
        bad = torch.tensor([-3.0, -3.0, 0.0, 3.0])
        lg, lb = sh.listwise_loss(torch, good, blocks, targets), sh.listwise_loss(torch, bad, blocks, targets)
        self.assertLess(float(lg), float(lb))
        lg.backward()
        self.assertTrue(torch.isfinite(good.grad).all())
        head = sh.make_head(torch, 8)
        self.assertEqual(tuple(head(torch.zeros(5, 8)).shape), (5, 1))

    def test_spearman(self):
        self.assertAlmostEqual(sh.spearman([1, 2, 3], [10, 20, 30]), 1.0)
        self.assertAlmostEqual(sh.spearman([1, 2, 3], [3, 2, 1]), -1.0)
        self.assertEqual(sh.spearman([1, 1], [1, 2]), 0.0)


if __name__ == '__main__':
    unittest.main()
