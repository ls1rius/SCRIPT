import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from script import run_qwen_memory as writer


class WriterFlow(unittest.TestCase):
    def test_writer_and_receipts(self):
        def generate(proc, model, dest, prompts, frames, limit):
            texts = ['{"summary":"person walking","entities":["person"]}' if f
                     else '{"starts":[0]}' for f in frames]
            writer.save(dest.with_suffix('.input.json'), prompts)
            writer.save(dest.with_suffix('.output.json'), dict(texts=texts))
            return texts

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            tape = d/'7b/banks/stream_test'
            tape.parent.mkdir(parents=True)
            tape.write_bytes(b'fixture')
            bank = {'20': [1,31], 'tape_sha': writer.sha(tape)}
            writer.save(d/'banks.json', {'test':bank})
            cfg = dict(model='fixture', baseline=tmp, batch=2, clip_tokens=10, scene_tokens=10)
            calls = []
            with patch.object(writer, 'load_model', return_value=(None, None)), \
                 patch.object(writer, 'replay_packets', return_value=(None,[1,31],[None,None])), \
                 patch.object(writer, 'generate', generate), patch('torch.cuda.max_memory_allocated',return_value=0):
                writer.write_bank(d,cfg,lambda stage,**info:calls.append((stage,info['video'])),False)
            self.assertEqual(calls, [(s,'test') for s in ('captions','captions','grouping','sealed')])
            for name in ('clip-0000','scene-0000'):
                writer.verify_batch(d/'test'/name)
            self.assertEqual(writer.read(d/'seal.json')['streams']['test'],writer.sha(d/'test/sealed.json'))
