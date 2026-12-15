import json
import unittest

import numpy as np

from script_core.qwen_hierarchy import (
    documents, group_requests, hierarchy, observation, rank_memory, segment_times,
    select_views, visual_scores,
)
from script.run_qwen_comparison import summarize


def example(i):
    return dict(times=[30*i+j for j in range(20)], summary=f'clip {i}',
                entities=['red hat'] if i % 2 == 0 else [])


class HierarchyTests(unittest.TestCase):
    def test_sampling(self):
        self.assertEqual(segment_times([0., 29.2, 30.]), [[0., 29.2], [30.]])
        for times in ([], [0, 0], [2, 1], [0, 60], list(range(21))):
            with self.assertRaises(ValueError):
                segment_times(times)

    def test_raw_fallback_and_deduplication(self):
        good = observation('{"summary":"May not be moving","entities":["child","child"]}')
        self.assertEqual(good["entities"], ["child"])
        self.assertEqual(good["summary"], "May not be moving")
        for value in ('[]', '{}', 'broken', '{"summary":"x","entities":[3]}'):
            self.assertEqual(observation(value), dict(valid=False, summary=value, entities=[]))

    def test_overlap_and_provenance(self):
        clips = [example(i) for i in range(27)]
        self.assertEqual([s for s,_ in group_requests(clips)], [(0,24), (21,27)])
        memory = hierarchy(clips, ['{"starts":[0,12,22]}', '{"starts":[0,2]}'])
        self.assertEqual(memory["cuts"], [0,12,23])
        mentions = [m for s in memory['scenes'] for m in s['mentions']]
        self.assertEqual(len(set(m['id'] for m in mentions)), 14)
        self.assertEqual(memory["scenes"][-1]['last'], 799)

    def test_malformed_grouping_keeps_evidence(self):
        memory = hierarchy([example(i) for i in range(3)], ['{"starts":[0,9]}'])
        self.assertEqual(memory['cuts'], [0,1,2])
        self.assertEqual(len(documents(memory)), 5)

    def test_entity_can_change_rank(self):
        memory = hierarchy([example(0), example(1)], ['{"starts":[0]}'])
        vectors = np.array([[.6,.8],[.7,.714],[1.,0.]])
        ranks = rank_memory(memory, vectors, np.array([1.,0.]))
        self.assertLess(ranks['F'][0], ranks['F'][1])
        self.assertGreater(ranks['H'][0], ranks['H'][1])
        self.assertEqual(ranks['entity'][1], ranks['F'][1])

    def test_equal_budget_incomplete_tail(self):
        clips = [example(i) for i in range(6)]
        clips[-1]['times'] = [150.]
        scores = {t: t for c in clips for t in c['times']}
        result = select_views(clips, [1,2,3,4,5,6], scores)
        self.assertEqual(len(result['fill']), 3)
        self.assertEqual(len(set(result['times'])), 16)
        self.assertEqual(result['times'], sorted(result['times']))
        self.assertIn(150., result['times'])

    def test_option_permutation(self):
        images = np.array([[1.,1.],[2.,1.],[1.,3.]])
        queries = np.array([[1.,0.],[.4,.6],[0.,1.]])
        np.testing.assert_allclose(visual_scores(images,queries),
                                   visual_scores(images,queries[[0,2,1]]))

    def test_shared_ties_and_gate(self):
        rows = {str(i):dict(key=str(i//3), gold=1, tokens=1500, measured={},
                          pred=dict(H=[1]*24, F=[0]*12+[1]*12, M=[0]*24))
                for i in range(12)}
        stats = summarize(rows)
        self.assertEqual(stats["HF"]["gain"], 6)
        self.assertTrue(stats["pass"])
        rows.pop('0')
        self.assertFalse(summarize(rows)['pass'])

    def test_no_numeric_cut_example_or_cross_video_facts(self):
        from script_core.qwen_hierarchy import GROUP_PROMPT
        self.assertNotIn('[0,', GROUP_PROMPT)
        clips = [example(0)]
        self.assertEqual(hierarchy(clips, ['{"starts":[0]}'])['cuts'], [0])
        bad = hierarchy(clips, ['{"starts":[0,3]}'])
        self.assertIsNone(bad["windows"][0]["parsed"])
        self.assertEqual(bad['cuts'], [0])

    def test_reader_bank_singleton(self):
        import tempfile
        from pathlib import Path
        from script.run_qwen_comparison import read_memory
        from script.run_qwen_memory import save, sha, hashes
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            folder = d/"sample"
            folder.mkdir()
            clip = dict(example(0), call="clip-0000", row=0)
            dest = folder/clip["call"]
            for suffix in ["input", "output"]:
                save(dest.with_suffix("."+suffix+".json"), {})
            save(dest.with_suffix(".receipt.json"), hashes(dest))
            memory = hierarchy([clip], ['{"starts":[0]}'])
            seal = folder/"sealed.json"
            save(seal, memory)
            bank = {"20":clip["times"]}
            self.assertEqual(read_memory(d,"sample",sha(seal),bank),memory)
            dest.with_suffix(".input.json").write_text("changed")
            with self.assertRaises(ValueError):
                read_memory(d,"sample",sha(seal),bank)
