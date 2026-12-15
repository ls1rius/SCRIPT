import unittest
from script.diagnose_haven_dense_speech import coverage


class TestTranscriptCoverage(unittest.TestCase):
    def test_half_open_intervals(self):
        row=dict(times=[1,10],dialogue=dict(selected=[dict(start=5,end=10)]))
        self.assertEqual(coverage(row,[1,5]),'visual')
        self.assertEqual(coverage(row,[5,10]),'audio')
        self.assertEqual(coverage(row,[10,11]),'visual')
        self.assertEqual(coverage(row,[3,5]),'neither')
        self.assertEqual(coverage(row,[9,11]),'both')
        self.assertEqual(coverage(row,None),'unannotated')
        self.assertEqual(coverage(dict(dialogue=None),[1,2]),'silent')
