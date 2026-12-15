from dataclasses import replace
import unittest

import numpy as np

from script_core.stream_layers import build_memory, parse, projection, rank, restore_history


class TestLayers(unittest.TestCase):
    def setUp(self):
        self.segs = [dict(index=i, frames=[dict(ms=30000*i+3)], raw='No cup here.',
                          available_after_segment=i) for i in range(10)]
        self.parsed = [parse(s['raw'], 'person | looks for | cup | empty hands')
                       for s in self.segs]
        self.vectors = np.eye(2)[[0]*5+[1]*5]

    def graph(self, n):
        return build_memory('v', self.segs[:n], self.parsed[:n], self.vectors[:n], 'tape', 'hash')

    def test_no_header_no_merge(self):
        graph = self.graph(10)
        self.assertEqual(graph['observations'][0]['label'], 'No cup here.')
        self.assertEqual(len(graph['scenes']), 2)
        entity = graph['entities']['5.0.subject']
        self.assertEqual(entity['candidate'], '4.0.subject')
        self.assertIsNone(entity['identity'])
        self.assertEqual(len(graph['states']), 10)
        self.assertEqual(parse('No words.', 'bad line\nx|y')['fields'], [])

    def test_snapshot_and_undo(self):
        h = restore_history(self.graph(10))
        self.assertFalse(h.current(29999))
        past = h.current(30000)
        self.assertEqual(len(past), 1)
        old = past[0]
        ev = h.observe(replace(old, known=310000, description='unclear', source='replay'), replay=True)
        correction = h.decide(0, ev, 'misread', 320000)
        self.assertEqual(h.current(30000), past)
        self.assertNotIn(0,h.current(320000))
        self.assertEqual(h.current(320000)[1],h.current(300000)[1])
        h.undo(correction,330000)
        self.assertIn(old,h.current(330000).values())

    def test_prefix_and_determinism(self):
        emb={'No cup here.':np.array([1.,0.]), 'person looks for cup empty hands':np.array([0.,1.])}
        self.parsed[-1]=parse('No cup here.','')
        full=projection(self.graph(10),emb)
        prefix=projection(self.graph(4),emb)
        for a,b in zip(full,prefix):
            np.testing.assert_allclose(a[:4],b)
        self.assertEqual(rank(full,np.array([0.,1.]))['selected'],list(range(8)))
