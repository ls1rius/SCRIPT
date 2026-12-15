from dataclasses import replace
import unittest

from script_core.stream_revision import History, Observation


class RevisionTests(unittest.TestCase):
    def setUp(self):
        self.h = History()
        self.o = Observation('v#1', 'kitchen', 'lift', 'cup1', 'possibly empty', 10, 20, 20)
        self.h.observe(self.o)
        self.h.observe(replace(self.o, entity='cup2', description='blue', source='v#2'))

    def replay(self, **kwargs):
        return self.h.observe(replace(self.o, known=50, source='v#3', **kwargs), replay=True)

    def test_change(self):
        e = self.replay(start=35, end=40, description='full', event='pour')
        i = self.h.decide(0, e, 'change', 60)
        with self.assertRaises(ValueError):
            self.h.decide(0, e, 'change', 61)
        self.assertEqual(self.h.current(60, at=15)[0], self.o)
        self.assertFalse(self.h.current(60, at=25))
        self.assertEqual(self.h.current(60, at=35)[i].description, 'full')
        self.h.undo(i, 70)
        self.assertFalse(self.h.current(70, at=35))
        self.assertIn(i, self.h.current(60))

    def test_instance(self):
        e = self.replay(entity='cup3')
        i = self.h.decide(0, e, 'instance', 60)
        self.assertFalse(self.h.current(60, entity='cup1'))
        self.assertEqual(self.h.current(60)[1].description, 'blue')
        self.assertEqual(self.h.current(60)[i].description, self.o.description)
        self.assertEqual(len(self.h.snapshot(49)[0]), 2)
        self.assertEqual(self.h.current(59)[0], self.o)
        with self.assertRaises(KeyError):
            self.h.decide(0, e, 'instance', 65)
        j = self.h.undo(i, 70)
        self.assertEqual(self.h.current(70)[j], self.o)

    def test_misread(self):
        e = self.replay(description='not empty')
        before = self.h.current(50)
        self.h.decide(0, e, 'unresolved', 55)
        self.assertEqual(before, self.h.current(55))
        self.assertEqual(self.h.snapshot(55)[1][-1].evidence, e)
        i = self.h.decide(0, e, 'misread', 60)
        self.assertEqual(self.h.current(60)[i].description, 'not empty')
        self.assertEqual(self.h.snapshot(60)[0][0], self.o)

    def test_reject(self):
        with self.assertRaises(ValueError):
            replace(self.o, end=21)
        e = self.replay(entity='cup3', description='full')
        for reason in ('instance', 'misread', 'change'):
            with self.assertRaises(ValueError):
                self.h.decide(0, e, reason, 60)
        with self.assertRaises(ValueError):
            self.h.decide(0, e, 'unresolved', 49)
        with self.assertRaises(ValueError):
            self.h.current(20, at=30)
        with self.assertRaises(ValueError):
            self.h.observe(self.o)
