from dataclasses import replace
import unittest
from script_core.stream_supplement import SupplementHistory
from script_core.stream_revision import Observation


class SupplementTests(unittest.TestCase):
    def setUp(self):
        self.h=SupplementHistory()
        self.a=Observation('v:4','talk','logo','brand','visible',4,5,5)
        self.h.observe(self.a)
        self.b=Observation('v:2','talk','slide','product','claim on slide',2,3,8)
        self.e=self.h.observe(self.b,replay=True)

    def test_asof(self):
        h=self.h
        i=h.publish(self.e,9,review='review2',source='v:2')
        self.assertEqual(h.current(8),{0:self.a})
        self.assertEqual(h.current(9,at=2),{i:self.b})
        self.assertEqual(h.current(9,at=3),{})
        self.assertEqual(h.reviews(8),{})
        h.undo(i,10)
        self.assertEqual(h.current(10),{0:self.a})
        self.assertEqual(h.reviews(10),{i:'review2'})
        self.assertEqual(h.current(9,at=2),{i:self.b})
        with self.assertRaises(ValueError):
            h.publish(self.e,11,review='new',source='v:2')

    def test_scope(self):
        h=self.h
        for when,name,review in [(7,'v:2','early'),(9,'v:4','other'),(9,'v:2',' ')]:
            with self.assertRaises(ValueError):
                h.publish(self.e,when,review=review,source=name)
        h.observe(replace(self.b,entity='other'),replay=True)
        with self.assertRaises(ValueError):
            h.publish(self.e,10,review='ambiguous',source='v:2')
        self.assertEqual(h.current(10),{0:self.a})

    def test_review_reuse(self):
        h=self.h
        h.publish(self.e,9,review='r',source='v:2')
        j=h.observe(replace(self.b,source='v:1',known=10),replay=True)
        with self.assertRaises(ValueError):
            h.publish(j,11,review='r',source='v:1')
