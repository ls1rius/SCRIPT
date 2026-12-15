from fractions import Fraction
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'script'))
from execute_twin_early import clip, inspect_pair


class EarlyContext(unittest.TestCase):
    def test_prefix_rejected_before_access(self):
        with patch('execute_twin_early.av.open') as opened:
            with self.assertRaises(ValueError):
                clip('unused',0,Fraction(1,4),Fraction(1,5))
            opened.assert_not_called()

    def test_retain_and_local_need_no_source(self):
        a = np.zeros((196,336,3),np.uint8)
        with patch('execute_twin_early.clip') as decoder, patch(
                'execute_twin_early.relation',return_value={'support':True}) as matches:
            for delta,action in [(19,'keep'),(20,'local'),(35,'local'),(50,'local'),(51,'keep')]:
                result, frames = inspect_pair([a,a+delta], cv2.SIFT_create(),
                                              'unused',0,Fraction(1,4))
                self.assertEqual(result['action'],action)
                self.assertEqual(result['final'],'B' if delta==51 else 'same')
                self.assertIsNone(frames)
            decoder.assert_not_called()
            self.assertEqual(matches.call_count,3)
