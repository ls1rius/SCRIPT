"""Paired scoring after all writer, reader, and source seals are verified."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.run_semantic_pilot import read,write,reader,guard,gold_labels,predict


def paired(rows, field, other):
    delta = np.array([r[field][2] for r in rows.values()],int)-np.array(
        [r[field][other] for r in rows.values()],int)
    v = {r['key']:0 for r in rows.values()}
    for r,x in zip(rows.values(),delta):
        v[r['key']]+=int(np.sum(x))
    scale = 24 if field=='ok' else 1
    return dict(gain=float((delta>0).sum()/scale),loss=float((delta<0).sum()/scale),
                net=float(delta.sum()/scale),positive=sum(t>0 for t in v.values()),
                negative=sum(t<0 for t in v.values()),by_video={k:t/scale for k,t in v.items()})


def score(d):
    cfg=read(d/'design.json')
    pilot=Path(cfg['pilot'])
    base=Path(read(pilot/'design.json')['baseline'])
    a,b,c=[guard(f/'7b') for f in (base,pilot,d)]
    route=read(d/'retrieval.json')
    assert reader.sha(d/'plans.json')==route['plans']
    assert reader.sha(pilot/'trace.json')==cfg['trace']
    flat=read(pilot/'trace.json')
    plans=read(d/'plans.json')
    assert plans.keys()==flat.keys() and len(plans)==94
    assert {f.stem for f in c.glob('*.json')}-{'anchor','gate','progress'}==set(plans)-set(route['aliases'])
    sparse=Path(read(base/'design.json')['sparse'])
    labels=gold_labels(Path(read(sparse/'design.json')['baseline']))
    path=Path('workdirs/online-cell-capacity-20261213-r1/locations.json')
    assert reader.sha(path)=='d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d'
    intervals={r['uid']:r['interval'] for r in read(path)['rows'] if r['interval']}
    memory=read(d/'memory_seal.json')
    assert all(reader.sha(d/f)==v for f,v in memory['hashes'].items())
    graphs={k:read(d/k/'memory.json') for k in memory['stats']}
    rows={}
    for u,r in plans.items():
        k=r['key']
        x=read(a/(u+'.json'))['M']
        y=read(b/(u+'.json'))['T']
        z=y if u in route['aliases'] else read(c/(u+'.json'))['C']
        assert x['presentation']==y['presentation']==z['presentation']==flat[u]['original']['views']['M']
        assert r['plain']==flat[u]['selected']
        assert r['selected']==sorted(r['rank'][:8])
        assert (r['plain']==r['selected'])==(u in route['aliases'])
        answers=[x,y,z]
        ok=np.array([predict(item,labels[u])==labels[u] for item in answers],int)
        lo,hi=intervals[u]
        def hit(times):
            return int(any(lo<=t<hi for t in times))
        frames=graphs[k]['evidence']['frames']
        visual=hit(x['presentation'])
        text=[hit(f['ms']/1000 for i in ix for f in frames[str(i)]) for ix in (r['plain'],r['selected'])]
        rows[u]=dict(key=k,interval=[lo,hi],gold=int(labels[u]),ok=ok.tolist(),
                     correct=ok.mean(1).tolist(),tokens=[v['tokens'] for v in answers],
                     source_hit=[visual]+text,union=[visual]+[max(visual,t) for t in text],
                     overlap=len(set(r['plain'])&set(r['selected'])))
    comparisons={field:[paired(rows,field,j) for j in [0,1]] for field in ('ok','source_hit','union')}
    ca,cb=comparisons['ok']
    totals=np.sum([r['correct'] for r in rows.values()],0)
    assert np.allclose(totals[:2],[43+1/3,44.5])
    passed=min(ca['net'],cb['net'])>=3 and cb['positive']>=3
    weak=cb['net']>0 or comparisons['source_hit'][1]['net']>=3
    result=dict(complete=True,n=len(rows),arms=['visual','flat','structured'],totals=totals.tolist(),
                hits=np.sum([r['source_hit'] for r in rows.values()],0).tolist(),
                union=np.sum([r['union'] for r in rows.values()],0).tolist(),
                tokens=np.mean([r['tokens'] for r in rows.values()],0).tolist(),
                overlap=float(np.mean([r['overlap'] for r in rows.values()])),
                decision='continue' if passed else 'inspect' if weak else 'stop')
    print(result,ca,cb)
    write(d/'report.json',dict(result,comparisons=comparisons,rows=rows))


if __name__=='__main__':
    score(Path(sys.argv[1]))
