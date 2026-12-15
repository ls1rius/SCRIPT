import unittest
import numpy as np
from script_core.stream_ocr import blocks,rank,terms


class OCRTests(unittest.TestCase):
    def test_prefix(self):
        x=np.eye(19)
        x[5]=-x[4]
        a=list(blocks(x))
        self.assertEqual(a[0]['change'],5)
        self.assertEqual(a[1]['change'],8)
        self.assertEqual(a[:2],list(blocks(x[:16])))
        self.assertTrue(a[-1]['eos'])
        self.assertEqual(a[-1]['closed'],18)

    def test_budget(self):
        docs={i:terms('single') if i%2 else set() for i in range(30)}
        x=rank('which single single',docs,list(docs),list(range(16)))
        self.assertEqual(x['added'],[13,15,17,19])
        self.assertEqual(len(set(x['selected'])),16)
        y=rank('unknown',docs,list(docs),list(range(16)))
        self.assertEqual(y['selected'],list(range(16)))
