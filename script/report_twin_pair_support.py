"""Support on both selected frames with an optional DL uncertainty trigger."""
from pathlib import Path
import sys
import numpy as np
from write_stream_ocr import read,save,sha


def policies(scores,links):
    x=np.asarray(scores,dtype=float)
    if x.shape!=(2,4) or not np.isfinite(x).all() or sorted(sum(links,[]))!=[0,1,2,3]:
        raise ValueError('invalid frame bank')
    (a,b),(c,d)=links
    pairs={'X':sorted([a,d]),'Y':sorted([b,c])}
    values={p:{k:float(f(x[i,v])) for k,v in pairs.items()} for p,i,f in
            [('minimum',0,min),('mean',0,np.mean),('maximum',0,max),('generic',1,min)]}
    actions={p:'Y' if v['Y']>v['X'] else 'X' for p,v in values.items()}
    actions.update(strong='X',weak='Y',base='DL')
    return dict(values=values,pairs=pairs,actions=actions)


def route(d):
    seal=read(d/'seal.json')
    plan=read(d/'plan.json')
    src=Path(read(d/'design.json')['source'])
    cases=read(src/'7b/cases.json')
    assert len(plan)==284 and plan.keys()==seal['files'].keys()==cases.keys()
    out={}
    for key,r in plan.items():
        path=d/'encoded'/(key+'.json')
        assert sha(path)==seal['files'][key]
        data=read(path)
        bank=path.with_suffix('.npz')
        assert sha(bank)==data['bank'] and data['texts'][0]==r['stem'] and data['source']==r['sha']
        with np.load(bank) as z:
            x=z['txt'].astype(float)@z['vis'].astype(float).T
            assert np.allclose(x,data['scores'],rtol=0,atol=1e-12)
        c=cases[key]
        raw=sorted(c['archived']['DL']['raw'],reverse=True)
        gap=raw[0]-raw[1]
        row=policies(data['scores'],r['links'])
        assert all(c['arms'][k]==v for k,v in row['pairs'].items())
        out[key]=dict(**row,gap=gap,trigger=gap<=1,query=data['query_seconds'],build=data['image_seconds'])
    save(d/'routes.json',out)
    save(d/'routing_seal.json',dict(sha=sha(d/'routes.json'),source=sha(d/'seal.json')))


def randomize(mask,swaps):
    assert mask.shape==swaps.shape and mask.shape[1]==2
    rng=np.random.default_rng(1214)
    result=np.zeros_like(swaps)
    prob=np.zeros(2)
    for j in range(2):
        m=mask[:,j]
        if m.any():
            result[m,j]=rng.permutation(swaps[m,j])
            prob[j]=swaps[m,j].mean()
    assert np.array_equal(result.sum(0),(swaps & mask).sum(0))
    return result,prob


def group(src,meta,cases,routes,ids,conditional):
    from script.run_twin_linked_qa import normalized,credit,contrast
    mask=np.array([[not conditional or routes[u+'_'+s]['trigger'] for s in 'AB'] for u in ids])
    swaps=np.array([[routes[u+'_'+s]['actions']['minimum']=='Y' for s in 'AB'] for u in ids])
    rand,prob=randomize(mask,swaps)
    keys=[normalized(meta[u]) for u in ids]
    rows={}
    scores={p:[] for p in [*next(iter(routes.values()))['actions'],'random']}
    for i,u in enumerate(ids):
        q=meta[u]
        pair={p:[] for p in scores}
        for j,side in enumerate('AB'):
            key=u+'_'+side
            c=cases[key]
            r=routes[key]
            assert c['question']==q['question'] and c['options']==q['options'] and max(c['times'])<q['t_query']
            pred=read(src/'7b/shards/s0'/f'{key}.json')
            assert pred['DL']['raw']==c['archived']['DL']['raw']
            row=rows[key]={}
            for p,a in dict(**r['actions'],random='Y' if rand[i,j] else 'X').items():
                arm=a if mask[i,j] else 'DL'
                v=pred[arm]
                assert v['image_tokens']==168
                frames=[c['times'][idx] for idx in c['arms'][arm]]
                iv=q['evidence_intervals']
                hit=None if not iv else all(any(lo<=t<=hi for t in frames) for lo,hi in iv[side])
                points=credit(v['raw'],ord(q['answer_'+side.lower()])-65)
                pair[p].append(points)
                extra=pred['DL']['tokens'] if conditional and arm!='DL' else 0
                row[p]=dict(arm=arm,frames=frames,hit=hit,credit=float(points.mean()),tokens=v['tokens'],
                            total_tokens=v['tokens']+extra,reader=v['seconds'])
        for p in scores:
            scores[p].append(pair[p])
    scores={p:np.asarray(v) for p,v in scores.items()}
    paired={p:v.prod(1) for p,v in scores.items()}
    expected=(scores['strong']*(1-prob[None,:,None])+scores['weak']*prob[None,:,None]).prod(1).sum()/720
    stats={}
    for p,v in paired.items():
        views=[x[p] for x in rows.values()]
        delta=paired['minimum']-v
        hits=[x['hit'] for x in views if x['hit'] is not None]
        stats[p]=dict(correct=v.sum()/720,gain=(delta>0).sum()/720,loss=(delta<0).sum()/720,
                      hits=[sum(hits),len(hits)],swaps=sum(x['arm']=='Y' for x in views),
                      **{k:None if any(x[k] is None for x in views) else float(np.mean([x[k] for x in views]))
                         for k in ('tokens','total_tokens','reader')})
    tests={p:contrast(keys,paired['minimum']-paired[p]) for p in ('strong','generic','mean')}
    ok=all(t['ci95'][0]>0 and t['sign_p']<.05 for t in tests.values()) and stats['minimum']['correct']>expected
    return dict(n=len(ids),stems=len(set(keys)),triggers=int(mask.sum()),tests=tests,stats=stats,
                expected=expected,passed=bool(ok),rows=rows)


def score(d):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from script.run_twin_linked_qa import sources,reader
    cfg=read(d/'design.json')
    src=Path(cfg['source'])
    reader.clean.verify(src/'7b')
    assert sha(d/'routes.json')==read(d/'routing_seal.json')['sha']
    routes=read(d/'routes.json')
    cases=read(src/'7b/cases.json')
    _,_,_,meta=sources(src)
    exclude={k[:-2] for k in read(Path(cfg['previous'])/'swaps/trace.json')}
    assert len(exclude)==7
    out={}
    for task in ('HSR','EOR'):
        for conditional in (False,True):
            for reduced in (False,True):
                ids=[u for u,q in meta.items() if q['task']==task and not (reduced and u in exclude)]
                name=task+('_conditional' if conditional else '')+('_reduced' if reduced else '')
                s=out[name]=group(src,meta,cases,routes,ids,conditional)
                if not conditional and not reduced:
                    assert s['stats']['base']['correct']==read(src/'report.json')['stats'][task]['totals']['DL']
                print(name,s['n'],s['stats']['minimum']['correct'],s['expected'],s['passed'])
    save(d/'report.json',out)


if __name__=='__main__':
    {'route':route,'score':score}[sys.argv[2]](Path(sys.argv[1]))
