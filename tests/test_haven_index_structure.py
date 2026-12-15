import unittest
from script.audit_haven_index_structure import structure
from script_core.haven_tools import build_index


class TestIndexStructure(unittest.TestCase):
    @staticmethod
    def index():
        return build_index(dict(
            clips=[dict(times=[i],summary=str(i),entities=['same']) for i in range(3)],
            scenes=[dict(span=[0,1]),dict(span=[1,3])]),lambda _: 'combined')

    def test_distinct_instances_and_identical_singleton_text(self):
        report=structure(self.index(),lambda docs:[513 if t=='combined' else 1 for t in docs])
        self.assertEqual(report['duplicate_scenes'],1)
        self.assertEqual(report['mentions'],3)
        self.assertEqual(report['mentioned_clips'],3)
        self.assertEqual(report['distinct_mention_strings'],1)
        self.assertEqual(report['overlong'],1)

    def test_wrong_entity_parent(self):
        index=self.index()
        entity=next(r for r in index['records'].values() if r['kind']=='entity')
        entity['sources']=['invalid']
        with self.assertRaises(AssertionError):
            structure(index,lambda docs:[1]*len(docs))
