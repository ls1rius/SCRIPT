"""Score alternates using only closed visual memory and the current query."""
from pathlib import Path
import sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_stream_replay_qa import ROOT,read,write,reader
from script_core.stream_evidence_veto import veto


def plan(d):
    start=time.monotonic()
    src=ROOT/read(d/'design.json')['source']
    for name,h in read(src/'seal.json').items():
        assert reader.sha(src/name)==h
    base=ROOT/read(src/'design.json')['source']
    cfg=read(ROOT/read(base/'design.json')['access']/'design.json')
    alt=ROOT/cfg['text']
    dense=ROOT/cfg['continuous']
    spec=read(alt/'seal.json')
    assert reader.sha(alt/'jobs.json')==spec['jobs'] and reader.sha(alt/'text.npz')==spec['sha']
    jobs=read(alt/'jobs.json')
    with np.load(alt/'text.npz') as z:
        vectors=dict(zip(z['texts'].tolist(),z['features'].astype(float)))
    routing=read(src/'routing.json')
    assert set(jobs)==set(routing) and len(jobs)==1096
    records={}
    for key in sorted({r['key'] for r in routing.values()}):
        path=dense/'gpu/shards/s0'/f'{key}.npz'
        assert reader.sha(path)==read(dense/'verified'/f'{key}.json')['input']
        with np.load(path) as z:
            keys=z['keys'].astype(float)
        keys/=np.linalg.norm(keys,axis=1,keepdims=True)
        original=read(src/'traces'/f'{key}-FW.json')['original']
        assert len(set(original))==len(original)==169
        for u,r in routing.items():
            if r['key']!=key:continue
            assert jobs[u]['key']==key
            choices=np.stack([vectors[t] for t in jobs[u]['text'][1:]])
            choices/=np.linalg.norm(choices,axis=1,keepdims=True)
            calibration=keys[original]@choices.T
            out={}
            for a,alias in r['aliases'].items():
                if alias=='base':
                    out[a]=dict(n=0)
                    continue
                before=r['base']
                after=r['views'][alias]
                assert not r['trigger'] and set(before)<=set(original)
                ids=sorted(set(before)|set(after))
                z=(keys[ids]@choices.T-calibration.mean(0))/calibration.std(0).clip(1e-10)
                assert len(ids)>16
                out[a]=dict(n=len(ids)-16,ids=ids,z=z.tolist(),alias=alias,
                    **{mode:veto(before,after,ids,z,mode) for mode in ('specific','shift','absolute')})
            records[u]=dict(key=key,arms=out)
    write(d/'plan.json',records)
    write(d/'seal.json',dict(sha=reader.sha(d/'plan.json'),seconds=time.monotonic()-start))
    print(len(records))


if __name__=='__main__':
    plan(Path(sys.argv[1]))
