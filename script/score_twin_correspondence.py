"""Replay sealed local-match policies against archived reader outputs."""
import sys
from pathlib import Path
import numpy as np
from write_stream_ocr import read,save,sha
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_twin_linked_qa import sources,normalized,credit,contrast,reader


def run(d):
    seal=read(d/'seal.json')
    assert seal['sha']==sha(d/'routes.json')
    routes=read(d/'routes.json')
    ids=seal['parents'][42:]
    assert set(routes)=={u+'_'+side for u in ids for side in 'AB'} and len(ids)==100
    src=Path(read(d/'design.json')['source'])
    reader.clean.verify(src/'7b')
    _,_,_,meta=sources(src)
    plan=read(d/'plan.json')
    cases=read(src/'7b/cases.json')
    result={}
    for task in ('HSR','EOR'):
        subset=[u for u in ids if meta[u]['task']==task]
        keys=[normalized(meta[u]) for u in subset]
        policies=list(next(iter(routes.values()))['actions'])
        scores={p:[] for p in policies}
        rows={}
        swaps=np.array([[routes[u+'_'+s]['actions']['linked']=='Y' for s in 'AB'] for u in subset])
        prob=swaps.mean(0)
        rng=np.random.default_rng(1214)
        random=np.stack([rng.permutation(v) for v in swaps.T],axis=1)
        scores['random']=[]
        for i,u in enumerate(subset):
            q=meta[u]
            pair={p:[] for p in scores}
            for j,side in enumerate('AB'):
                key=u+'_'+side
                c=cases[key]
                r=routes[key]
                assert sha(d/'features'/f'{key}.npz')==r['features']
                assert c['question']==q['question']==plan[key]['stem'] and c['options']==q['options']
                assert c['ordinals']==plan[key]['ordinals'] and max(c['times'])<q['t_query']
                pred=read(src/'7b/shards/s0'/f'{key}.json')
                assert pred['DL']['raw']==c['archived']['DL']['raw']
                row=rows[key]={}
                for p,arm in dict(**r['actions'],random='Y' if random[i,j] else 'X').items():
                    v=pred[arm]
                    assert v['image_tokens']==168
                    frames=[c['times'][idx] for idx in c['arms'][arm]]
                    intervals=q['evidence_intervals']
                    hit=None if not intervals else all(any(lo<=t<=hi for t in frames) for lo,hi in intervals[side])
                    points=credit(v['raw'],ord(q['answer_'+side.lower()])-65)
                    pair[p].append(points)
                    cost=r['feature_time']+r['crossed' if p=='crossed' else 'linked']['seconds'] if p in ('linked','crossed','inverted') else 0
                    row[p]=dict(arm=arm,frames=frames,hit=hit,credit=float(points.mean()),tokens=v['tokens'],
                                reader=v['seconds'],route=cost)
            for p in scores:
                scores[p].append(pair[p])
        scores={p:np.array(v) for p,v in scores.items()}
        paired={p:v.prod(1) for p,v in scores.items()}
        expected=(scores['strong']*(1-prob[None,:,None])+scores['weak']*prob[None,:,None]).prod(1).sum()/720
        stats={}
        for p,v in paired.items():
            rows_p=[x[p] for x in rows.values()]
            diff=paired['linked']-v
            hits=[x['hit'] for x in rows_p if x['hit'] is not None]
            stats[p]=dict(correct=v.sum()/720,gain=(diff>0).sum()/720,loss=(diff<0).sum()/720,
                          hits=[sum(hits),len(hits)],swaps=sum(x['arm']=='Y' for x in rows_p),
                          **{k:None if any(x[k] is None for x in rows_p) else float(np.mean([x[k] for x in rows_p])) for k in ('tokens','reader','route')})
        tests={p:contrast(keys,paired['linked']-paired[p]) for p in ('strong','crossed')}
        ok=all(t['ci95'][0]>0 and t['sign_p']<.05 for t in tests.values()) and stats['linked']['correct']>expected
        result[task]=dict(n=len(subset),clusters=len(set(keys)),stats=stats,tests=tests,expected=expected,
                          swap_rate=prob.tolist(),passed=bool(ok),rows=rows)
        print(task,len(subset),expected,stats['linked'],tests)
    save(d/'report.json',result)


if __name__=='__main__':
    run(Path(sys.argv[1]))
