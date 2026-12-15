"""Seal query-only routing before joining the two branches and references."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_twin_relation import ARMS,requests,sha,save


def read(path):
    return json.loads(path.read_text())


def decide(raw):
    probs={}
    for arm in ARMS:
        logits=np.asarray(raw[arm],dtype=np.float64)
        assert logits.shape==(2,2,4) and np.isfinite(logits).all()
        avg=(logits[:,0]+logits[:,1,::-1])/2
        p=np.exp(avg-avg.max(axis=1,keepdims=True))
        probs[arm]=p/p.sum(axis=1,keepdims=True)
    scores={arm:p[:,:2].sum(axis=1) for arm,p in probs.items()}
    scores.update(same=probs['linked'][:,0],distinct=probs['linked'][:,1])
    actions={arm:'XY'[int(v.argmax())] for arm,v in scores.items()}
    actions.update(inverse='Y' if actions['linked']=='X' else 'X',strong='X',weak='Y',base='DL')
    return dict(probs={k:v.tolist() for k,v in probs.items()},scores={k:v.tolist() for k,v in scores.items()},
                actions=actions,stop='one pre substituted; other post retained')


def route(d):
    cfg=read(d/'design.json')
    seal=read(d/'seal.json')
    assert read(d/'control/queue_status.json')['state']=='complete'
    for name,h in seal['sha'].items():
        assert sha(d/name)==h
    plan=read(d/'plan.json')
    req=list(requests(plan))
    assert len(req)==3408 and cfg['batch']==12
    out={}
    costs=[]
    for off in range(0,len(req),12):
        stem=d/'raw'/f'{off:04}'
        x=read(stem.with_suffix('.in.json'))
        y=read(stem.with_suffix('.out.json'))
        assert x['requests']==req[off:off+12]
        assert len(y['raw'])==len(x['masks'])==12 and len(x['grid'])==24
        key=req[off]['key']
        assert key not in out and all(v['key']==key for v in x['requests'])
        raw={arm:np.array(y['raw'][4*i:4*i+4]).reshape(2,2,4) for i,arm in enumerate(ARMS)}
        tokens={arm:sum(map(sum,x['masks'][4*i:4*i+4])) for i,arm in enumerate(ARMS)}
        out[key]=dict(**decide(raw),tokens=tokens,offset=off)
        costs.append(y['seconds'])
    save(d/'routing.json',out)
    save(d/'routing_seal.json',dict(sha=sha(d/'routing.json'),seconds=sum(costs),batches=len(costs)))


def score(d):
    assert sha(d/'routing.json')==read(d/'routing_seal.json')['sha']
    from script.run_twin_linked_qa import sources,normalized,credit,contrast,reader
    root=Path(read(d/'design.json')['source'])
    reader.clean.verify(root/'7b')
    _,_,_,meta=sources(root)
    plan=read(d/'plan.json')
    routes=read(d/'routing.json')
    cases=read(root/'7b/cases.json')
    assert set(cases)==set(routes)==set(plan)
    policies=list(next(iter(routes.values()))['actions'])
    result={}
    for task in ('HSR','EOR'):
        ids=[u for u,q in meta.items() if q['task']==task]
        keys=[normalized(meta[u]) for u in ids]
        assert len(ids)==(77 if task=='HSR' else 65)
        for conditional in (False,True):
            rows={}
            scores={p:[] for p in policies}
            for u in ids:
                q=meta[u]
                pair={p:[] for p in policies}
                for side in 'AB':
                    key=u+'_'+side
                    c=cases[key]
                    assert c['question']==plan[key]['stem']==q['question'] and c['options']==q['options']
                    assert c['ordinals']==plan[key]['ordinals'] and max(c['times'])<q['t_query']
                    pred=read(root/'7b/shards/s0'/f'{key}.json')
                    assert pred['DL']['raw']==c['archived']['DL']['raw']
                    a,b=sorted(c['archived']['DL']['raw'],reverse=True)[:2]
                    triggered=not conditional or a-b<=1
                    rows[key]=dict(gap=a-b,trigger=triggered,arms={})
                    for policy in policies:
                        arm=routes[key]['actions'][policy] if triggered else 'DL'
                        v=pred[arm]
                        assert v['image_tokens']==168
                        frames=[c['times'][i] for i in c['arms'][arm]]
                        gold=ord(q['answer_'+side.lower()])-65
                        points=credit(v['raw'],gold)
                        pair[policy].append(points)
                        intervals=q['evidence_intervals']
                        hit=None if not intervals else all(any(lo<=t<=hi for t in frames) for lo,hi in intervals[side])
                        router=policy if policy in ARMS else 'linked'
                        extra=routes[key]['tokens'][router] if triggered and policy not in ('strong','weak','base') else 0
                        total=v['tokens']+extra+(pred['DL']['tokens'] if conditional and arm!='DL' else 0)
                        rows[key]['arms'][policy]=dict(arm=arm,frames=frames,hit=hit,credit=float(points.mean()),
                            final_tokens=v['tokens'],total_tokens=total,reader_seconds=v['seconds'])
                for policy in policies:
                    scores[policy].append(pair[policy])
            paired={p:np.asarray(v).prod(1) for p,v in scores.items()}
            stats={}
            for p in policies:
                arr=[v['arms'][p] for v in rows.values()]
                hits=[x['hit'] for x in arr if x['hit'] is not None]
                delta=paired['linked']-paired[p]
                stats[p]=dict(pairs=float(paired[p].sum()/720),single=float(np.sum(scores[p])/720),
                    hits=[sum(hits),len(hits)],gain_by_linked=float((delta>0).sum()/720),
                    loss_by_linked=float((delta<0).sum()/720),**{k:float(np.mean([v[k] for v in arr]))
                    for k in ('final_tokens','total_tokens','reader_seconds')})
            assert stats['base']['pairs']==read(root/'report.json')['stats'][task]['totals']['DL']
            tests={p:contrast(keys,paired['linked']-paired[p]) for p in ('strong','crossed','relevance')}
            ok=all(t['ci95'][0]>0 and t['sign_p']<.05 for t in tests.values())
            ok=ok and stats['linked']['hits'][0]>stats['crossed']['hits'][0]
            result[task+('_conditional' if conditional else '')]=dict(n=len(ids),stems=len(set(keys)),
                stats=stats,tests=tests,passed=bool(ok),rows=rows)
    save(d/'report.json',result)


if __name__=='__main__':
    {'route':route,'score':score}[sys.argv[2]](Path(sys.argv[1]))
