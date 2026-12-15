"""Query only after closing the OCR stream. Score after route seal."""
from pathlib import Path
import time
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.write_stream_ocr import sha,save,read
from script_core.stream_ocr import terms,rank,blocks

ACCESS=Path('workdirs/stream-replay-access-20261214-r1')
LABELS=Path('workdirs/online-cell-capacity-20261213-r1/locations.json')


def plan(d):
    cfg=read(d/'design.json')
    key=cfg['key']
    src=Path(cfg['dense'])
    f=src/'gpu/shards/s0'/f'{key}.npz'
    assert sha(f)==read(src/'verified'/f'{key}.json')['input']
    seal=read(d/'seal.json')
    assert sha(d/'blocks.json')==seal['blocks']
    plans=read(d/'blocks.json')
    with np.load(f) as z:
        assert plans==list(blocks(z['keys']))
        times=z['ts']
    indices={a:[r[a] for r in plans] for a in ('change','periodic')}
    indices['union']=sorted(set(indices['change'])|set(indices['periodic']))
    assert set(indices['union'])==set(map(int,seal['receipts']))
    docs={}
    costs={}
    for i in indices['union']:
        p=d/'raw'/f'{i:05}.json'
        assert sha(p)==seal['receipts'][str(i)]
        rec=read(p)
        assert rec['input']['index']==i and rec['input']['ms']==times[i]
        for name,h in rec['hashes'].items():
            assert sha(d/'raw'/name)==h
        rows=p.with_suffix('.tsv').read_text().splitlines()
        words=[s.split('\t',11)[-1] for s in rows if s.startswith('5\t')]
        docs[i]=terms(' '.join(words))
        costs[i]=dict(ocr=rec['seconds'],png=p.with_suffix('.png').stat().st_size,
                      tsv=p.with_suffix('.tsv').stat().st_size)
    summary={a:{k:sum(costs[i][k] for i in ids) for k in ('ocr','png','tsv')} for a,ids in indices.items()}
    assert sha(ACCESS/'access.json')==read(ACCESS/'seal.json')['sha']
    prior=read(ACCESS/'access.json')
    alt=Path(read(ACCESS/'design.json')['text'])
    assert sha(alt/'jobs.json')==read(alt/'seal.json')['jobs']
    jobs=read(alt/'jobs.json')
    out={}
    for u,v in prior.items():
        if v['key']!=key:continue
        assert jobs[u]['key']==key
        tick=time.monotonic()
        stem=jobs[u]['text'][0]
        arms={a:rank(stem,docs,ids,v['M']) for a,ids in indices.items()}
        out[u]=dict(stem=stem,base=v['M'],arms=arms,seconds=time.monotonic()-tick)
    assert out
    save(d/'routes.json',out)
    save(d/'routing_seal.json',dict(sha=sha(d/'routes.json'),costs=summary,n=len(out),source=sha(d/'seal.json')))
    print(key,len(out),summary)


def report(d):
    cfg=read(d/'design.json')
    assert sha(d/'routes.json')==read(d/'routing_seal.json')['sha']
    assert sha(LABELS)=='d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d'
    labels={r['uid']:r['interval'] for r in read(LABELS)['rows'] if r['key']==cfg['key'] and not r['clock']}
    with np.load(Path(cfg['dense'])/'gpu/shards/s0'/(cfg['key']+'.npz')) as z:
        times=z['ts']
    cases={}
    for u,r in read(d/'routes.json').items():
        interval=labels[u]
        views={'base':sorted(r['base'])}
        for a,v in r['arms'].items():
            assert len(set(v['selected']))==len(v['selected'])==16
            assert set(r['base'][:12])<=set(v['selected'])
            views[a]=v['selected']
        hits={a:[i for i in ids if interval and interval[0]*1000<=times[i]<interval[1]*1000]
              for a,ids in views.items()}
        cases[u]=dict(interval=interval,hits=hits,added={a:v['added'] for a,v in r['arms'].items()})
    summary={}
    for a in ('base','change','periodic','union'):
        valid=[u for u,v in cases.items() if u!='2083' and v['interval']]
        def wins(x,y):
            return [u for u in valid if cases[u]['hits'][x] and not cases[u]['hits'][y]]
        summary[a]=dict(n=len(valid),hits=sum(bool(cases[u]['hits'][a]) for u in valid),
                        gain=wins(a,'base'),loss=wins('base',a))
    save(d/'report.json',dict(cases=cases,summary=summary))
    print(summary)
    if '2083' in cases:print(cases['2083'])


if __name__=='__main__':
    {'plan':plan,'report':report}[sys.argv[2]](Path(sys.argv[1]))
