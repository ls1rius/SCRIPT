import tempfile
import unittest
from pathlib import Path
from script.run_haven_interface import clone_if_same
from script.run_qwen_memory import save,read,sha
from script_core.haven_query import adapt_request,run_query


class Interface(unittest.TestCase):
    def test_literal_finish(self):
        self.assertEqual(adapt_request('finish')[0],{'action':'finish','gap':''})
        self.assertRaises(ValueError,adapt_request,'finish now')

    def test_nested_and_ambiguous(self):
        valid='{"action":"inspect","gap":"12.3, 14"}'
        self.assertEqual(adapt_request(valid)[0]['start'],12.3)
        for raw in ['{"action":"inspect","gap":"12.3, 14","start":11}',
                    '{"action":"inspect","gap":"about 12, 14"}',
                    '{"action":"clip","query":"","gap":"horse"}']:
            self.assertIsNone(adapt_request(raw)[1])

    def test_gap_is_query_only(self):
        class Fake:
            overview={}
            def find(self,q,levels,n):
                return dict(query=q,selected=[])
        raw='{"action":"clip","gap":"test phrase"}'
        logs={}
        def infer(tag,prompt,times,limit):
            if tag=='final':
                return [1,0,0,0]
            return raw
        result=run_query('Q',Fake(),[1],infer,logs.__setitem__,adapt=True)
        self.assertEqual(result['stop'],'duplicate request')
        self.assertEqual(logs['step-0']['raw'],raw)
        self.assertEqual(logs['step-0']['search']['query'],'test phrase')
        self.assertEqual(logs['step-0']['event']['evidence'],[])

    def test_cached_decision(self):
        class Fake:
            def apply_chat_template(self,content,**kwargs):
                return content[0]['content'][0]['text']
        with tempfile.TemporaryDirectory() as tmp:
            peer=Path(tmp)
            dest=peer/'copy'
            dest.mkdir()
            save(peer/'x.input.json',dict(text='same',limit=3,frames=[]))
            save(peer/'x.output.json',dict(value='test'))
            self.assertIsNone(clone_if_same(Fake(),{},peer,dest,'x','other',[],3))
            self.assertEqual(clone_if_same(Fake(),{},peer,dest,'x','same',[],3),'test')
            self.assertEqual(read(dest/'x.output.json')['from_parent'],sha(peer/'x.output.json'))
