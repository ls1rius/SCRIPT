import json
import unittest
import numpy as np
from script_core.haven_tools import build_index
from script_core.haven_query import Search, sample, run_query


class Tools(unittest.TestCase):
    def setUp(self):
        self.mem = dict(clips=[dict(times=[i*30+1],summary=f'not certain {i}',entities=['red'])
                               for i in range(22)], scenes=[dict(span=[i,i+1]) for i in range(22)])
        self.prompts = []
        def summary(p):
            self.prompts.append(p)
            return 'uncertain'
        self.index = build_index(self.mem,summary)
        self.search = Search(self.index,lambda texts:np.ones((len(texts),2)))

    def test_provenance(self):
        self.assertEqual(len(self.prompts),3)
        self.assertEqual(self.search.overview['span'],[0,22])
        results = self.search.find('red',['entity'],2)
        self.assertEqual([r['mention'] for r in results['selected']],['0/0','1/0'])
        self.assertEqual(results['selected'][1]['context'],'not certain 1')
        self.mem['scenes'].pop()
        with self.assertRaises(ValueError):
            build_index(self.mem,lambda p:'test')

    def test_frame_bounds(self):
        t = list(range(200))
        for a,b in [(-1,1),(3,2),(0,201),(float('nan'),2),(True,3),(0,51)]:
            with self.assertRaises(ValueError):
                sample(t,a,b,True)
        frames = sample(t,0,200,False)
        self.assertEqual((frames[0],frames[-1],len(set(frames))),(0,199,50))
        self.assertEqual(sample(t,4,7,True),[4,5,6])

    def run_plan(self,actions):
        calls = []
        logs = {}
        def model(tag,prompt,times,limit):
            calls.append((tag,prompt,times))
            if not limit:
                return [0,2,2,1]
            if times:
                return 'observed only'
            return json.dumps(actions.pop(0))
        result = run_query('question',self.search,list(range(200)),model,logs.__setitem__)
        self.assertEqual(result['answer'],'B')
        self.assertEqual(calls[-1][0],'final')
        return result,calls,logs

    def test_plan(self):
        old = json.dumps(self.index)
        result,calls,logs = self.run_plan([dict(action='entity',gap='appearance',query='red'),
            dict(action='inspect',gap='text',start=0,end=200),
            dict(action='recap',gap='action',start=2,end=6),dict(action='finish',gap='')])
        self.assertEqual(result['actions'],3)
        self.assertEqual(len(logs['step-0']['search']['ranking']),22)
        self.assertEqual(len(calls[2][2]),50)
        self.assertEqual(calls[4][2],[2,3,4,5])
        self.assertIn('observed only',calls[-1][1])
        self.assertEqual(old,json.dumps(self.index))

    def test_nested_interval(self):
        action = dict(action='inspect',gap=dict(start=12,end=15))
        result,calls,logs = self.run_plan([action,dict(action='finish',gap='')])
        self.assertEqual(calls[1][2],[12,13,14])
        self.assertEqual(json.loads(logs['step-0']['raw']), action)
        self.assertEqual(logs['step-0']['event']['request']['gap'],'')
        for bad in [dict(action,start=16),dict(action,gap=dict(start=-1,end=2)),
                    dict(action,gap=dict(start=1,end=4,other='extra'))]:
            self.assertEqual(self.run_plan([bad])[0]['stop'],'invalid request')

    def test_stop(self):
        for requests,reason in [([{}],'invalid request'),
            ([dict(action='scene',gap='event',query='test')]*2,'duplicate request'),
            ([dict(action='clip',gap='event',query=str(i)) for i in range(11)],'step limit')]:
            result,_,_ = self.run_plan(requests)
            self.assertEqual(result['stop'],reason)
            self.assertLessEqual(result['actions'],10)
