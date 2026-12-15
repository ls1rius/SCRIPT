import unittest
from script.report_haven_paired import summary
from script_core.haven_query import run_query


class NoSearch:
    overview = {'text':'example'}
    def find(self,*args):
        return dict(selected=[])


class Paired(unittest.TestCase):
    def test_control_same_final(self):
        calls = []
        def infer(tag,prompt,times,limit):
            if limit:
                return '{"action":"finish","gap":""}'
            calls.append(prompt)
            return [1,1,1,1]
        for use in (False,True):
            r = run_query('Q',NoSearch(),[0,1],infer,lambda *args:None,tools=use)
            self.assertEqual(r['answer'],'A')
        self.assertEqual(calls[0],calls[1])

    def test_gate_and_denominators(self):
        def case(text,tool,seen,hit):
            base = dict(tokens=100,final_tokens=100,seconds=1.5,correct=text)
            return dict(M=base,text=base,tools=dict(base,correct=tool,hit=hit,
                seconds=2 if seen else None,reused=not seen,frames=[2] if seen else [],
                calls=3,stop='planner finish'))
        rows={'a':case(False,True,True,True),'b':case(True,True,False,False)}
        res=summary(rows)
        self.assertTrue(res['signal'])
        self.assertEqual(res['tools']['timed'],1)
        self.assertEqual(res['tools']['seconds'],2)
        rows['c']=case(True,False,True,None)
        res=summary(rows)
        self.assertFalse(res['signal'])
        self.assertEqual(res['tools_vs_text']['loss'],1)
        self.assertEqual(res['visual_labeled'],1)
