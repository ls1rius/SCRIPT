from dataclasses import replace
import unittest
from script_core.stream_revision import Observation
from script_core.stream_endpoint_links import EndpointHistory


class LinkTests(unittest.TestCase):
    def setUp(self):
        h=self.h=EndpointHistory()
        self.a=Observation('v0','s','lift','mug','empty',1,2,2)
        h.observe(self.a)
        self.b=Observation('v1','s','fill','mug','full',5,6,7)
        self.ev=h.observe(self.b,replay=True)
        self.v=h.decide(0,self.ev,'change',8)

    def edit(self,i,t,**delta):
        old=self.h.current(t)[i]
        ev=self.h.observe(replace(old,known=t,source=str(t),**delta),replay=True)
        return self.h.decide(i,ev,'instance' if 'entity' in delta else 'misread',t)

    def test_chain(self):
        h=self.h
        ev=h.observe(replace(self.a,start=9,end=10,known=11,source='v2'),replay=True)
        h.decide(self.v,ev,'change',12)
        self.assertEqual(len(h.links(12)),2)
        mid=self.edit(self.v,13,entity='cup')
        self.assertEqual(h.links(13),())
        self.assertEqual([r.status for r in h.links(13,audit=True)],['later_unavailable','earlier_unavailable'])
        again=self.edit(mid,14,description='uncertain')
        restored=h.undo(again,15)
        self.assertFalse(h.links(15))
        restored=h.undo(restored,16)
        self.assertEqual(len(h.links(16)),2)
        self.assertEqual(h.links(16)[0].later_head,restored)
        h.undo(restored,17)
        self.assertFalse(h.links(17))
        self.assertEqual(len(h.current(17)),2)
        self.assertEqual(len(h.links(12)),2)

    def test_withdraw_and_reuse(self):
        h=self.h
        self.assertFalse(h.links(7,audit=True))
        h.undo(self.v,9)
        self.assertFalse(h.links(9))
        i=h.decide(0,self.ev,'change',10)
        self.assertEqual([r.decision for r in h.links(10)],[i])
        self.assertEqual(len(h.links(10,audit=True)),2)

    def test_restored_head_as_parent(self):
        h=self.h
        a=h.undo(self.edit(0,9,entity='second'),10)
        with self.assertRaises(ValueError):
            h.undo(a,11)
        h.undo(self.v,12)
        h.decide(a,self.ev,'change',13)
        self.assertEqual(h.links(13)[0].earlier,a)
        h.undo(self.edit(a,14,description='full'),15)
        self.assertEqual(len(h.links(15)),1)
        self.assertFalse(h.current(15,at=2))
        self.assertEqual(h.current(15,at=1)[len(h.snapshot(15)[1])-1],self.a)

    def test_independent(self):
        h=self.h
        obs=replace(self.a,known=9,source='v3',entity='other')
        idx=h.observe(obs,replay=True)
        u=h.publish(idx,10,review='approved',source='v3')
        i=self.edit(u,11,description='checked')
        h.undo(h.undo(i,12),13)
        self.assertFalse(h.current(13,entity='other'))
        self.assertEqual(h.links(8),h.links(13))
