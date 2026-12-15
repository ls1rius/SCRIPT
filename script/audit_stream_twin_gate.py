"""Paired historical-state audit from frozen before/after interventions."""
import sys
from pathlib import Path
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_twin_linked_qa import reader, sources, read, normalized, credit, contrast

ARMS=('DL','PL','X','Y')
POLICY=dict(base='DL',fixed='PL',gate='PL',strong='X',weak='Y')


def decisions(root):
    d=root/'7b'
    reader.clean.verify(d)
    assert read(d/'control/queue_status.json')['state']=='complete'
    cases=read(d/'cases.json')
    folder=d/'shards/s0'
    assert {p.stem for p in folder.glob('*.json')}==set(cases)|{'progress'}
    assert read(folder/'progress.json')['completed']==len(cases)==284
    obs=read(root/'sealed.json')['results']
    result={}
    for k,c in cases.items():
        peaks=obs[k]['peaks'][:2]
        a,b=peaks
        expected=dict(DL=[a+1,b+1],PL=[a,b],X=[a,b+1],Y=[a+1,b])
        views={arm:[c['ordinals'][i] for i in c['arms'][arm]] for arm in ARMS}
        assert views=={arm:sorted(v) for arm,v in expected.items()}
        raw=c['archived']['DL']['raw']
        x,y=sorted(raw,reverse=True)[:2]
        assert np.isfinite(x-y)
        trigger=x-y<=1
        chosen={p:(v if p=='fixed' or trigger else 'DL') for p,v in POLICY.items()}
        result[k]=dict(peaks=peaks,views=views,gap=x-y,trigger=trigger,chosen=chosen,
            extra={p:len(set(views[v])-set(views['DL'])) for p,v in chosen.items()},
            action='inspect_pre_transition' if trigger else 'keep_post_transition')
    return result


def random_gate(x,flags):
    """Exact pair-credit table integrated over priorities, permuting joint actions."""
    n=len(x)
    table=np.stack([(x[:,0,a]*x[:,1,b]).sum(1) for a,b in ((0,0),(0,1),(1,0),(1,1))],1)
    mask=flags[:,0]*2+flags[:,1]
    actual=table[np.arange(n),mask].sum()
    rng=np.random.default_rng(12142026)
    null=[]
    for _ in range(50):
        picks=rng.permuted(np.tile(mask,(1000,1)),axis=1)
        null.extend(table[np.arange(n),picks].sum(1))
    baseline=table[:,0].sum()
    return dict(expected_net=float((table.mean(0)@np.bincount(mask,minlength=4)-baseline)/720),
                observed_net=float((actual-baseline)/720),
                p=float((1+np.sum(np.asarray(null)>=actual))/50001))


def summarize(root, plan, meta, task):
    d=root/'7b'
    cases=read(d/'cases.json')
    ids=[uid for uid,q in meta.items() if q['task']==task]
    keys=[normalized(meta[uid]) for uid in ids]
    raw=[]
    flags=[]
    costs={p:[] for p in POLICY}
    hits={p:[] for p in POLICY}
    log={}
    for uid in ids:
        q=meta[uid]
        sides=[]
        trigger=[]
        for side in 'AB':
            k=uid+'_'+side
            c=cases[k]
            assert max(c['times'])<q['t_query'] and q['options']==c['options'] and q['question']==c['question']
            pred=read(d/'shards/s0'/f'{k}.json')
            assert all(pred[a]['raw']==c['archived'][a]['raw'] for a in ('PL','DL'))
            assert len({pred[a]['tokens'] for a in ARMS})==1
            assert all(pred[a]['image_tokens']==168 for a in ARMS)
            truth=ord(q['answer_'+side.lower()])-65
            side_credit=[credit(pred[a]['raw'],truth) for a in ARMS]
            sides.append(side_credit)
            trigger.append(int(plan[k]['trigger']))
            log[k]={}
            for p,arm in plan[k]['chosen'].items():
                t=pred[arm]
                second=plan[k]['trigger'] and p in ('gate','strong','weak')
                costs[p].append([t['tokens'],t['tokens']*(1+second),plan[k]['extra'][p]])
                intervals=q['evidence_intervals']
                if intervals:
                    covered=all(any(lo<=idx/4<=hi for idx in plan[k]['views'][arm])
                                for lo,hi in intervals[side])
                    hits[p].append(int(covered))
                log[k][p]=float(side_credit[ARMS.index(arm)].mean())
        raw.append(sides)
        flags.append(trigger)
    x=np.asarray(raw)
    flags=np.asarray(flags)
    assert x.shape==(len(ids),2,4,720)
    paired={}
    stats={}
    for p,arm in POLICY.items():
        single=x[:,:,ARMS.index(arm)]
        if p not in ('base','fixed'):
            single=np.where(flags[:,:,None],single,x[:,:,0])
        pair=single.prod(1)
        paired[p]=pair
        costs_arr=np.asarray(costs[p])
        stats[p]=dict(pairs=float(pair.sum()/720),single=float(single.sum()/720),
                      gain=float((pair>paired['base']).sum()/720),
                      loss=float((pair<paired['base']).sum()/720),
                      tokens=float(costs_arr[:,0].mean()),total_input=float(costs_arr[:,1].mean()),
                      unique_new=int(costs_arr[:,2].sum()),hits=[sum(hits[p]),len(hits[p])])
    ref=read(root/'report.json')['stats'][task]
    for p,a in [('base','DL'),('fixed','PL')]:
        assert stats[p]['pairs']==ref['totals'][a]
    rand=random_gate(x,flags)
    t=contrast(keys,paired['gate']-paired['base'])
    assert np.isclose(rand['observed_net'],t['net'])
    strong=contrast(keys,paired['strong']-paired['weak'])
    return dict(n=len(ids),stems=len(set(keys)),triggers=int(flags.sum()),stats=stats,
        random=rand,test=t,strong_weak=strong,rows=log,
        passed=bool(t['sign_p']<.05 and t['ci95'][0]>0 and rand['p']<.05))


def main(d):
    root=Path(read(d/'design.json')['source'])
    if not (d/'plan.json').exists():
        with (d/'plan.json').open('x') as f:
            json.dump(decisions(root),f,indent=2)
    plan=read(d/'plan.json')
    assert plan==decisions(root)
    _,_,_,meta=sources(root)
    out={t:summarize(root,plan,meta,t) for t in ('HSR','EOR')}
    with (d/'report.json').open('x') as f:
        json.dump(out,f,indent=2)

if __name__=='__main__':
    main(Path(sys.argv[1]))
