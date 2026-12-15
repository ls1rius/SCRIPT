from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from script import run_haven_stage as stage
from script.run_qwen_memory import read,save,sha
from script.report_haven_stage import metrics
from script.audit_haven_probe import ArchivedSearch


class Stage(unittest.TestCase):
    def test_paired_counts(self):
        row=dict(key='a',stop='finish',total_tokens=10,final_tokens=5,final_seconds=1.,
                 elapsed=2.,calls=2,frames=4,actions=1,correct=True,previous=False,tie_mean=.5)
        report=metrics({'a':row,'b':dict(row,previous=True,correct=False,key='b')})
        self.assertEqual([report[k] for k in ('correct','net','gain','loss','up','down')],[1,0,1,1,1,1])

    def test_writer_and_three_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            tape=d/'stream_one'
            tape.write_bytes(b'123')
            sources={'one':(d,'hash',dict(tape=str(tape),tape_sha=sha(tape)))}
            memory=dict(clips=[dict(times=[1],summary='detail',entities=['dog'])],scenes=[dict(span=[0,1])])
            def fake_call(proc,model,dest,lookup):
                def infer(tag,prompt,ts,limit):
                    if limit:
                        return '{"action":"finish","gap":""}'
                    return [2,0,0,0]
                return infer
            def status(*args,**kwargs):
                pass
            idx=d/'index'
            (idx/'control').mkdir(parents=True)
            save(idx/'control/queue_status.json',dict(state='complete'))
            save(d/'speech.json',dict(one=dict(key='one',state='transcribed',
                chunks=[dict(start=0,end=2,text='hello',speaker=None)])))
            save(d/'speech-seal.json',dict(sha=sha(d/'speech.json')))
            spec=dict(speech=str(d),speech_version=sha(d/'speech-seal.json'),encoder='fake')
            with patch.object(stage,'load_model',return_value=(None,None)), \
                 patch.object(stage,'completion',fake_call), \
                 patch.object(stage,'read_memory',return_value=memory), \
                 patch.object(stage,'questions',return_value={'7':dict(key='one',question='Q')}), \
                 patch.object(stage,'embedder',return_value=lambda xs:np.ones((len(xs),1))), \
                 patch.object(stage,'replay_packets',return_value=(1,[1],[None])):
                stage.index_all(idx,spec,sources,status)
                for arm in ('text','visual','asr'):
                    (d/arm).mkdir()
                    stage.answer_all(d/arm,spec,sources,idx,arm,status)
                    folder=d/arm/'7'
                    self.assertEqual(read(folder/'result.json')['answer'],'A')
                    self.assertEqual((folder/'transcript.trace.json').exists(),arm=='asr')
                    self.assertEqual((folder/'step-0.trace.json').exists(),arm!='text')
                    self.assertEqual(sha(folder/'initial.trace.json'),sha(d/'text/7/initial.trace.json'))
                speech=read(d/'speech.json')['one']
                trace=read(d/'asr/7/transcript.trace.json')
                archived=ArchivedSearch(read(idx/'one/index.json'),[trace],speech)
                self.assertEqual(archived.dialogue('Q'),trace)
                trace['selected'][0]['text']='fabricated'
                with self.assertRaises(AssertionError):
                    ArchivedSearch(read(idx/'one/index.json'),[trace],speech).dialogue('Q')
                tape.write_bytes(b'changed')
                (d/'retry').mkdir()
                with self.assertRaises(AssertionError):
                    stage.answer_all(d/'retry',spec,sources,idx,'visual',status)
