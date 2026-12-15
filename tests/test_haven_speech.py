import copy
import unittest
import numpy as np

from script_core.haven_query import Search,run_query


class Speech(unittest.TestCase):
    def setUp(self):
        self.index = dict(root='g',records=dict(g=dict(kind='global',text='video'),
            c=dict(kind='clip',span=[0,1],text='clip',first=1,last=29)))
        self.speech = dict(key='v',state='transcribed',chunks=[
            dict(start=0,end=15,text=' ',speaker=None),
            dict(start=15,end=29.9,text='test speech',speaker=None)])

    def search(self, speech=None):
        return Search(self.index,lambda xx:np.ones((len(xx),1)),speech=speech,video='v')

    def test_isolation(self):
        visual = self.search()
        audio = self.search(self.speech)
        silent = self.search(dict(key='v',state='no audio track',chunks=[]))
        self.assertEqual(audio.find('Q',['clip'],5),visual.find('Q',['clip'],5))
        self.assertEqual(audio.dialogue('Q')['selected'][0]['chunk'],1)
        for s in (visual,silent):
            self.assertIsNone(s.speech)
            with self.assertRaises(ValueError):
                s.dialogue('Q')

    def test_reject_mismatch(self):
        with self.assertRaises(ValueError):
            self.search(dict(self.speech,key='wrong'))
        for field,x in [('start',14),('end',31),('speaker','Alice')]:
            transcript=copy.deepcopy(self.speech)
            transcript['chunks'][1][field]=x
            with self.assertRaises(ValueError):
                self.search(transcript)

    def test_dialogue_loop(self):
        def call(tag,prompt,times,limit):
            if tag=='step-0':
                return '{"action":"dialogue","query":"speech","gap":"who spoke"}'
            if tag=='step-1':
                return '{"action":"finish","gap":""}'
            self.assertEqual(tag,'final')
            self.assertIn('test speech',prompt)
            return [0.,0.,1.,0.]
        logs={}
        result=run_query('Q',self.search(self.speech),[0.,1.],call,logs.__setitem__)
        self.assertEqual(result['actions'],1)
        self.assertIsNone(logs['step-0']['event']['evidence'][0]['speaker'])
        self.assertEqual(logs['transcript']['selected'][0]['start'],15)
