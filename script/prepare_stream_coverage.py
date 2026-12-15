from pathlib import Path
import sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_stream_replay_qa import ROOT,read,write,reader
from script_core.stream_coverage import gaps


def plan(d):
    start=time.monotonic()
    src=ROOT/read(d/'design.json')['source']
    for name,h in read(src/'seal.json').items():
        assert reader.sha(src/name)==h
    base=ROOT/read(src/'design.json')['source']
    cfg=read(ROOT/read(base/'design.json')['access']/'design.json')
    dense=ROOT/cfg['continuous']
    routing=read(src/'routing.json')
    records={}
    for key in sorted({r['key'] for r in routing.values()}):
        path=dense/'gpu/shards/s0'/f'{key}.npz'
        assert reader.sha(path)==read(dense/'verified'/f'{key}.json')['input']
        with np.load(path) as z:
            keys=z['keys']
        for u,r in routing.items():
            if r['key']!=key:continue
            out={}
            for a,alias in r['aliases'].items():
                if alias=='base':
                    out[a]=dict(n=0)
                    continue
                before=r['base']
                after=r['views'][alias]
                ids=sorted(set(before)|set(after))
                assert not r['trigger'] and len(ids)>16 and len(before)==len(after)==16
                out[a]=dict(n=len(ids)-16,ids=ids,alias=alias,
                    **{mode:gaps(before,after,ids,keys[ids],mode) for mode in ('visual','shift','time')})
            records[u]=dict(key=key,arms=out)
    assert len(records)==1096
    write(d/'plan.json',records)
    write(d/'seal.json',dict(sha=reader.sha(d/'plan.json'),seconds=time.monotonic()-start))


if __name__=='__main__':
    plan(Path(sys.argv[1]))
