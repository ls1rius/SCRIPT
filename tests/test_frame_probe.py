import math
import unittest

from script_core import frame_probe as fp


def lp(*p):
    total = sum(p)
    return [math.log(x / total) for x in p]


class FrameProbe(unittest.TestCase):
    def test_times_and_sizes(self):
        times = fp.frame_times()
        self.assertEqual(len(times), 16)
        self.assertEqual((times[0], times[-1]), (5, 174))
        self.assertTrue(all(0 <= t < 180 for t in times))
        self.assertEqual(fp.frame_size(640, 360), (448, 252))
        self.assertEqual(fp.frame_size(480, 360), (336, 252))

    def test_policies(self):
        unsure = dict(text=lp(4, 3.5, 1, 1, 1), text_frames=lp(1, 1, 9, 1, 1), frames_only=lp(1, 1, 1, 9, 1))
        sure = dict(text=lp(97, 1, 1, 1, 1), text_frames=lp(1, 9, 1, 1, 1), frames_only=lp(1, 1, 1, 9, 1))
        self.assertEqual(fp.choose(unsure, 'text', None), 0)
        self.assertEqual(fp.choose(unsure, 'text_frames', None), 2)
        self.assertEqual(fp.choose(unsure, 'frames_only', None), 3)
        self.assertEqual(fp.choose(unsure, 'selective', 0.8), 2)
        # top-2 restriction: frames prefer C, but the switch may only pick A or B
        top2_case = dict(unsure, text_frames=lp(1, 2, 9, 1, 1))
        self.assertEqual(fp.choose(top2_case, 'selective_top2', 0.8), 1)
        self.assertEqual(fp.choose(sure, 'selective', 0.8), 0)
        self.assertEqual(fp.choose(sure, 'selective', 1.01), 1)

    def test_threshold_on_dev_only_and_evaluate(self):
        unsure = dict(text=lp(4, 3.5, 1, 1, 1), text_frames=lp(1, 1, 9, 1, 1), frames_only=lp(1, 1, 1, 9, 1))
        sure = dict(text=lp(97, 1, 1, 1, 1), text_frames=lp(1, 9, 1, 1, 1), frames_only=lp(1, 1, 1, 9, 1))
        scores = {'d1': unsure, 'd2': sure, 'r1': unsure, 'r2': sure}
        gold = {'d1': 2, 'd2': 0, 'r1': 0, 'r2': 0}
        t, correct = fp.select_threshold(scores, 'selective', ['d1', 'd2'], gold)
        self.assertEqual((correct, t), (2, 0.5))
        value = fp.evaluate(scores, gold, ['d1', 'd2'], ['r1', 'r2'])
        rest = value['policies']['selective']['rest']
        self.assertEqual((rest['correct'], rest['corrected'], rest['regressed']), (1, 0, 1))
        self.assertEqual(value['policies']['text']['all500']['correct'], 3)
        self.assertEqual(value['unsure_below_0.8']['n'], 2)



class Guided(unittest.TestCase):
    def test_guided_times(self):
        self.assertEqual(fp.guided_times([]), fp.frame_times())
        few = fp.guided_times([20, 22, 22])
        self.assertEqual(len(few), 16)
        self.assertTrue({20, 22} <= set(few))
        self.assertEqual(len(set(few)), 16)
        many = fp.guided_times(range(0, 100, 2))
        self.assertEqual(len(many), 16)
        self.assertTrue(all(t % 2 == 0 and t < 100 for t in many))
        self.assertEqual(fp.guided_times([200, -1]), fp.frame_times())


if __name__ == '__main__':
    unittest.main()
