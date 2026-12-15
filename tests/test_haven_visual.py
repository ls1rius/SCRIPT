import unittest
from script_core.haven_visual import visual_ranking,initial_visual,VisualFirst
from script_core.haven_query import Search
import numpy as np


class Route(unittest.TestCase):
    def setUp(self):
        self.clips=[dict(times=[1,2]),dict(times=[31,32])]
        self.ranks=visual_ranking(self.clips,{1:0,2:1,31:2,32:2})
        self.index=dict(root='g',records=dict(g=dict(kind='global'),a=dict(kind='clip',span=[0,1],first=1,last=2,text='A'),
               b=dict(kind='clip',span=[1,2],first=31,last=32,text='B')))

    def test_subsequent_search(self):
        result=initial_visual(self.index,'Q',self.ranks)
        old=Search(self.index,lambda xx:np.ones((len(xx),1)))
        search=VisualFirst(old,result)
        self.assertEqual(self.ranks[0]['time'],31)
        self.assertEqual(search.find('Q',['clip','scene','entity'],5)['selected'][0]['id'],'b')
        self.assertEqual(search.find('new',['clip'],4),old.find('new',['clip'],4))
        with self.assertRaises(ValueError):
            search.find('other',['clip','scene','entity'],5)

    def test_guards(self):
        with self.assertRaises(ValueError):
            initial_visual(self.index,'Q',self.ranks[::-1])
        with self.assertRaises(ValueError):
            initial_visual(self.index,'Q',self.ranks[:1])
        self.ranks[0]['time']=4
        with self.assertRaises(ValueError):
            initial_visual(self.index,'Q',self.ranks)
