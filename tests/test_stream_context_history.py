import unittest
from dataclasses import replace
from script_core.stream_revision import Observation
from script_core.stream_context_history import ContextHistory


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.h=ContextHistory()
        self.a=Observation('img0','s','e','a','x',0,1,1)
        self.b=Observation('img1','s','e','b','y',4,5,5)
        self.h.observe(self.a)
        self.h.observe(self.b)
        self.proof=self.h.observe(Observation('clip','s','e','unknown','clip',0,5,6),replay=True)

    def test_future_and_bad_scope(self):
        for args in [(0,1,2,5),(0,1,1,6),(1,0,2,6),(False,1,2,6)]:
            with self.assertRaises(ValueError):
                self.h.judge('shot','edit',*args,reason='review')
        self.assertFalse(self.h.reviews_at(10))

    def test_stale_and_pending(self):
        h=self.h
        head=h.judge('shot','edit',0,1,2,6,reason='review')
        h.judge('shot','unclear',0,1,2,7,reason='retract',previous=head)
        with self.assertRaises(ValueError):
            h.judge('shot','motion',0,1,2,8,reason='stale',previous=head)
        self.assertEqual(h.relations(7,0,1),{})
        self.assertEqual(h.relations(6,0,1),{'shot':'edit'})
        self.assertEqual(h.relations(5,0,1),{})

    def test_scoped_correction_and_restore(self):
        h=self.h
        h.judge('shot','edit',0,1,2,7,reason='cut')
        h.judge('context','same',0,1,2,8,reason='recognizable room')
        ev=h.observe(replace(self.b,description='corrected',source='new',known=9),replay=True)
        corrected=h.decide(1,ev,'misread',10)
        self.assertEqual(h.relations(10,0,corrected),{'shot':'edit'})
        with self.assertRaises(ValueError):
            h.relations(10,0,1)
        restored=h.undo(corrected,11)
        self.assertEqual(h.relations(11,0,restored),{'shot':'edit','context':'same'})
        self.assertEqual(h.relations(8,0,1),h.relations(11,0,restored))
