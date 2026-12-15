from dataclasses import asdict,replace
import unittest
from script_core.stream_pointer_view import Candidate,route


class PointerTests(unittest.TestCase):
    def test_contract(self):
        x=Candidate(1,'one',5,.8,.1,True)
        y=Candidate(2,'two',6,.2,.9,True)
        z=Candidate(3,'three',7,.7,.7,False)
        rows=[x,y,z,z]
        self.assertEqual([r.ms for r in route(rows,budget=2)],[2,1])
        p=route(rows,protected=1,budget=2)
        self.assertEqual([r.ms for r in p],[1,2])
        self.assertEqual(asdict(p[0]),dict(ms=1,jpeg='one',version=5,verify_retired=True))
        self.assertFalse(p[1].verify_retired)
        with self.assertRaises(ValueError):
            route(rows+[replace(x,jpeg='other')],budget=1)
        with self.assertRaises(ValueError):
            route([replace(x,revised=False)],budget=1)
