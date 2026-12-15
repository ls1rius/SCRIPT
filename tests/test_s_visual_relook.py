import unittest

from script_core import s_visual_relook as s


FINAL = dict(query_id='q', head='H', prompts=[
    'Here are a few examples. \nNone \n\n###\n\n' + s.START + 'Note.\nS0@[[0,1]] "C picks a cup"' + s.END +
    ' What? \n Options: \n A: x \n\n###\n\n tail'])


class Plan(unittest.TestCase):
    def test_parse_ranges_and_singles(self):
        d, t = s.parse_plan('DETAIL: Is the cloth blue?\nTIMES: 12-20, 45 to 50, 90')
        self.assertEqual(d, 'Is the cloth blue?')
        self.assertEqual(t, [(12, 20), (45, 50), (90, 90)])

    def test_parse_all_and_markdown(self):
        self.assertEqual(s.parse_plan('**DETAIL:** What tool?\n**TIMES:** ALL'), ('What tool?', 'ALL'))

    def test_parse_failure(self):
        self.assertEqual(s.parse_plan('I think C is cooking.'), (None, None))

    def test_reversed_range(self):
        self.assertEqual(s.parse_plan('DETAIL: x\nTIMES: 30-10')[1], [(10, 30)])


class Frames(unittest.TestCase):
    def test_uniform(self):
        u = s.uniform_seconds()
        self.assertEqual(len(u), 8)
        self.assertTrue(all(0 <= x < 180 for x in u))

    def test_targeted_within_range(self):
        t, how = s.targeted_seconds([(40, 60)])
        self.assertEqual(how, 'targeted')
        self.assertEqual(len(t), 8)
        self.assertTrue(all(40 <= x <= 60 for x in t))

    def test_widen_short_range(self):
        t, how = s.targeted_seconds([(100, 101)])
        self.assertTrue(how.startswith('targeted_widened'))
        self.assertEqual(len(set(t)), 8)

    def test_fallbacks(self):
        self.assertEqual(s.targeted_seconds('ALL')[1], 'uniform_fallback')
        self.assertEqual(s.targeted_seconds(None)[1], 'uniform_fallback')
        self.assertEqual(s.targeted_seconds([(300, 400)])[1], 'uniform_fallback')
        t, _ = s.targeted_seconds([(175, 250)])
        self.assertTrue(all(x <= 179 for x in t))


class Observation(unittest.TestCase):
    def test_inserted_before_question_only(self):
        out = s.with_observation(FINAL, [1, 2], 'A blue "cloth" is\nvisible.')
        p = out['prompts'][0]
        self.assertIn('VISUAL@[1,2] "Visual check of frames: A blue \'cloth\' is visible."' + s.END, p)
        self.assertEqual(p.replace('\nVISUAL@[1,2] "Visual check of frames: A blue \'cloth\' is visible."', ''),
                         FINAL['prompts'][0])
        self.assertEqual(out['head'], 'H')

    def test_plan_prompt_has_evidence_top2_options(self):
        p = s.plan_prompt(FINAL, 'What?', ['a', 'b', 'c', 'd', 'e'], [-3, -0.1, -2, -5, -1])
        self.assertIn('S0@[[0,1]] "C picks a cup"', p)
        self.assertIn('between option B and option E', p)
        self.assertIn('C: c', p)


class Evaluate(unittest.TestCase):
    def test_choose_threshold(self):
        sc = dict(base=[-0.01, -5, -5, -5, -5], relook_obs=[-5, -0.01, -5, -5, -5])
        self.assertEqual(s.choose(sc, 'relook_obs', None), 1)
        self.assertEqual(s.choose(sc, 'relook_obs', 0.9), 0)     # confident text -> keep
        self.assertEqual(s.choose(sc, 'relook_obs', 1.01), 1)


if __name__ == '__main__':
    unittest.main()
