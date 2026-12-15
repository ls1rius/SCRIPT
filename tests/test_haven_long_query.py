import unittest
import numpy as np
from script.haven_long_query import option_queries, pool, cached_queries


class LongQueryTest(unittest.TestCase):
    question = 'What happened?\n(A) one\n(B) two\n(C) three\n(D) four'

    def test_no_loss_or_option_reordering(self):
        parts = option_queries(self.question)
        self.assertEqual(parts[2], 'What happened?\n(C) three')
        self.assertEqual(self.question, parts[0]+''.join(x[x.index('\n'):] for x in parts[1:]))
        for bad in [self.question[:-4],self.question.replace('(D)','(B)'),self.question[14:]]:
            with self.assertRaises(ValueError):
                option_queries(bad)

    def test_short_inputs_and_documents_are_preserved(self):
        vectors = np.eye(4,dtype=np.float32)
        record = dict(question=self.question,parts=option_queries(self.question),
                      vectors=vectors.tolist(),pooled=[0.5]*4)
        encode = cached_queries(lambda x:x,{'id':record})
        self.assertEqual(encode(['short']), ['short'])
        self.assertEqual(encode(['a',self.question]), ['a',self.question])
        self.assertEqual(encode([self.question]).tolist(),[[0.5]*4])
        record['pooled'][1]=0
        with self.assertRaises(ValueError):
            cached_queries(None,{'id':record})

    def test_invalid_vectors(self):
        for x in [np.eye(3),np.zeros((4,3)),np.array([[1],[-1],[1],[-1]]),np.full((4,2),np.nan)]:
            with self.assertRaises(ValueError):
                pool(x)
