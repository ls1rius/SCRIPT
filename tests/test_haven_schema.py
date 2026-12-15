import json
import unittest
from script_core.haven_query import typed_prompt,TYPED_PLAN
from script.audit_haven_requests import classify


class TypedPlannerTest(unittest.TestCase):
    def test_planner_strips_clip_offsets_without_mutating_reader(self):
        data=dict(overview=dict(text='uncertain',first=2,last=150,span=[0,5],sources=['s0']),question='Q')
        planned=json.loads(typed_prompt(data).removeprefix(TYPED_PLAN))
        self.assertEqual(planned['overview'],dict(text='uncertain',first=2,last=150))
        self.assertEqual(data['overview']['span'],[0,5])
        self.assertEqual(planned['question'],'Q')

    def test_rejected_array(self):
        self.assertEqual(classify('{"action":"inspect","gap":[0,81]}',dict(span=[0,81]),'missing gap'),
                         'array equals global clip span')
        self.assertEqual(classify('{"action":"inspect","gap":[30,81]}',dict(span=[0,81]),'missing gap'),
                         'other numeric array')

    def test_reader_input_unchanged_for_identical_stop(self):
        from script_core.haven_query import run_query
        class Search:
            overview=dict(text='x',span=[0,81],first=0,last=2422,sources=['x'])
            def find(self,*args):
                return dict(selected=[])
        prompts=[]
        def call(tag,text,frames,limit):
            prompts.append(text)
            return '{"action":"finish","gap":"sufficient"}' if limit else [0,1,0,0]
        logged={}
        for typed in (False,True):
            run_query('Q',Search(),[0],call,lambda tag,row:logged.update({tag:row}),typed=typed)
        self.assertNotEqual(prompts[0],prompts[2])
        self.assertEqual(prompts[0],logged['step-0-original']['prompt'])
        self.assertEqual(prompts[1],prompts[3])
        self.assertNotIn('"span"',prompts[2])
