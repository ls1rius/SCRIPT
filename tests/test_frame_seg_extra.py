import unittest

from script_core import frame_seg_extra as fx
from tests.test_frame_seg import blocks


class FrameSegExtraTest(unittest.TestCase):
    def test_short_not_filled(self):
        chosen, info = fx.select(blocks([60, 30, 90]))
        self.assertEqual(info['k'], 3)
        self.assertEqual(len(chosen['segK_short']), 3)
        self.assertEqual(chosen['segK_short'], chosen['segK_only'])
        self.assertEqual(len(chosen['uniform_K']), 3)
        self.assertEqual(len(chosen['uniform16']), 16)

    def test_long_kept_or_merged(self):
        chosen, info = fx.select(blocks([6] * 30, dim=32))
        self.assertGreater(info['k'], 16)
        self.assertEqual(len(chosen['segK_short']), 16)
        self.assertEqual(len(chosen['segK_only']), info['k'])
        self.assertEqual(len(chosen['uniform_minK16']), 16)

    def test_comparisons_valid(self):
        for _, a, b in fx.comparisons():
            self.assertIn(a, fx.ARMS); self.assertIn(b, fx.ARMS)


if __name__ == '__main__':
    unittest.main()
