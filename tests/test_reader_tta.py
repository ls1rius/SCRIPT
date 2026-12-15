import math
import unittest

from script_core import reader_tta as rt

PROMPT = ('Some captions\n\n###\n\n Questions: What does c do?\n Options: \n A: one\n B: two\n C: three\n'
          ' D: four\n E: five\n\n###\n\n The prediction is:')


class ReaderTTATest(unittest.TestCase):
    def test_rotation_zero_identity_and_mapping(self):
        self.assertEqual(rt.rotate_prompt(PROMPT, 0), PROMPT)
        r = rt.rotate_prompt(PROMPT, 2)
        self.assertIn(' A: three\n', r); self.assertIn(' E: two\n', r)
        shown = [0.0, -1.0, -2.0, -3.0, -4.0]          # model prefers shown letter A = original option C (index 2)
        orig = rt.map_back(shown, 2)
        self.assertEqual(max(range(5), key=lambda i: orig[i]), 2)

    def test_rotation_rejects_odd_blocks(self):
        with self.assertRaises(ValueError):
            rt.rotate_prompt(PROMPT.replace(' E: five\n', ''), 1)
        r = rt.rotate_prompt(PROMPT.replace('Some captions', 'one'), 1)   # option text also elsewhere: still line-based
        self.assertTrue(r.startswith('one\n')); self.assertIn(' E: one\n', r)

    def test_frame_sets(self):
        s = rt.frame_sets()
        self.assertEqual(len(s['u16']), 16); self.assertEqual(len(s['u8']), 8)
        self.assertEqual(s['pm4'][0], s['u16'][0] - 4); self.assertEqual(s['pp4'][-1], s['u16'][-1] + 4)
        self.assertTrue(all(0 <= t < 180 for v in s.values() for t in v))
        self.assertEqual(rt.pass_frames('u16_h364'), ('u16', 364))
        self.assertEqual(rt.pass_frames('u16_h252_r3'), ('u16', 252))
        self.assertEqual(rt.rotation('u16_h252_r3'), 3)
        self.assertEqual(rt.frame_size(480, 360, 364), (476, 364))

    def test_ensemble_and_evaluate(self):
        e = rt.ensemble([[math.log(.9), math.log(.1), -50, -50, -50], [math.log(.2), math.log(.8), -50, -50, -50]])
        self.assertAlmostEqual(math.exp(e[0]), .55, places=6)
        ids = [f'q{i}' for i in range(6)]
        scores = {u: {a: [0.0, -1, -2, -3, -4] for a in rt.SCORED_ARMS} for u in ids}
        v = rt.evaluate(scores, {u: 0 for u in ids}, ids[:4], ids[4:])
        self.assertEqual(v['correct']['full+ens_all7']['all'], 6)
        for _, a, b in rt.comparisons():
            self.assertIn(a, rt.ARMS); self.assertIn(b, rt.ARMS)


if __name__ == '__main__':
    unittest.main()
