from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from script import run_haven_qa_parts as runner
from script.run_qwen_memory import save,sha,read


class QAParts(unittest.TestCase):
    def test_partition_requires_disjoint_sources(self):
        jobs={'1':{'key':'a','question':'Q'},'2':{'key':'b','question':'R'}}
        self.assertEqual(list(runner.group_jobs([['a'],['b']],{'a','b'},jobs,1)),['2'])
        with self.assertRaises(ValueError):
            runner.group_jobs([['a'],['a','b']],{'a','b'},jobs,0)

    def test_resume_after_interrupt(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            save(d/'design.json',{'out':str(d/'full')})
            base=d/'index'
            (base/'a').mkdir(parents=True)
            save(base/'a/index.json',{})
            save(base/'a/seal.json',{'index.json':sha(base/'a/index.json')})
            tape=d/'tape'
            tape.write_bytes(b'frames')
            jobs={'1':dict(key='a',question='q1'),'2':dict(key='a',question='q2')}
            args=(dict(encoder='e',lease_mib=22528),base,dict(a=dict(tape=str(tape),tape_sha=sha(tape))),
                  dict(a=dict(seal=sha(base/'a/seal.json'))),['a'],jobs,dict(arm='visual'),None,None)
            seen=[]
            def execute(folder,question,*args):
                seen.append(question)
                save(folder/'raw.json',question)
                if len(seen)==2:
                    raise RuntimeError('interrupted')
                save(folder/'result.json',dict(elapsed=1))
                save(folder/'seal.json',{p.name:sha(p) for p in folder.glob('*.json')})
            with patch.object(runner,'inputs',return_value=args),patch.object(runner,'execute',execute), \
                 patch.object(runner,'leased',side_effect=lambda d,g,m,job:job(lambda *a,**kw:None)), \
                 patch.object(runner,'load_model',return_value=(None,None)),patch.object(runner,'embedder'), \
                 patch.object(runner,'Search'),patch.object(runner,'completion'), \
                 patch.object(runner,'replay_packets',return_value=(None,[],[])):
                with self.assertRaises(RuntimeError):
                    runner.run(d,'visual',0)
                runner.run(d,'visual',0)
                with self.assertRaises(FileExistsError):
                    runner.run(d,'visual',0)
            root=d/'visual/0'
            self.assertEqual(seen,['q1','q2','q2'])
            self.assertEqual(read(root/'attempt-0001/interrupted-2/raw.json'),'q2')
            self.assertEqual(read(root/'done.json')['observed_case_seconds'],2)
            (root/'1/raw.json').write_text('tampered')
            with self.assertRaises(ValueError):
                runner.completed(root/'1')
