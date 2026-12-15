from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from script import run_haven_stage as stage
from script.assemble_haven_index import collect
from script.run_qwen_memory import read, save, sha


class Assembly(unittest.TestCase):
    def test_only_supplied_memories(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/'inputs.sha').write_text('')
            save(d/'groups.json',dict(groups=[['x']],model='model'))
            sub=d/'0'
            (sub/'control').mkdir(parents=True)
            save(sub/'control/queue_status.json',dict(state='complete'))
            (sub/'x').mkdir()
            save(sub/'x/seal.json',{})
            save(sub/'inputs.json',dict(x='memory'))
            entry=dict(memory='memory',calls=0,seal=sha(sub/'x/seal.json'))
            save(sub/'done.json',dict(streams=dict(x=entry),seconds=2))
            save(sub/'audit.json',dict(done=sha(sub/'done.json'),records=dict(x=dict(calls=0))))
            done,paths=collect(d,{'x':(sub,'memory',{})},'model')
            self.assertEqual(paths['x'],sub/'x')
            self.assertEqual(done['seconds'],2)
            with self.assertRaises(ValueError):
                collect(d,{'x':(sub,'changed',{})},'model')
            with self.assertRaises(ValueError):
                collect(d,{'x':(sub,'memory',{})},'other')

    def test_silent_arm_no_inference(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            tape=d/'stream_x'
            tape.write_bytes(b'tape')
            bank=dict(tape=str(tape),tape_sha=sha(tape))
            idx=d/'index'
            (idx/'control').mkdir(parents=True)
            save(idx/'control/queue_status.json',dict(state='complete'))
            (idx/'x').mkdir()
            save(idx/'x/index.json',dict(root='c',records={'c':dict(kind='clip',text='hello')}))
            save(idx/'x/seal.json',{'index.json':sha(idx/'x/index.json')})
            save(idx/'done.json',dict(streams=dict(x=dict(memory='m',seal=sha(idx/'x/seal.json')))))
            save(d/'speech.json',dict(x={'key':'x','state':'no audio track','chunks':[]}))
            save(d/'speech-seal.json',dict(sha=sha(d/'speech.json')))
            spec=dict(speech=str(d),speech_version=sha(d/'speech-seal.json'),encoder='e')
            peer=d/'visual'
            (peer/'7').mkdir(parents=True)
            save(peer/'7/result.json',dict(answer='C'))
            save(peer/'7/seal.json',{'result.json':sha(peer/'7/result.json')})
            jobs={'7':dict(question='q',key='x')}
            save(peer/'jobs.json',jobs)
            save(peer/'done.json',dict(index=sha(idx/'done.json'),seals={'7':sha(peer/'7/seal.json')}))
            save(peer/'score-seal.json',{'done.json':sha(peer/'done.json')})
            (d/'asr').mkdir()
            with patch.object(stage,'load_model',return_value=(None,None)), \
                 patch.object(stage,'questions',return_value=jobs), \
                 patch.object(stage,'replay_packets',return_value=(1,[1],[None])), \
                 patch.object(stage,'embedder',return_value=lambda xs:np.ones((len(xs),1))), \
                 patch.object(stage,'execute',side_effect=AssertionError('duplicate inference')):
                stage.answer_all(d/'asr',spec,dict(x=(d,'m',bank)),idx,'asr',lambda *a,**kw:None)
            self.assertEqual(read(d/'asr/done.json')['reused'],{'7':sha(peer/'7/seal.json')})
