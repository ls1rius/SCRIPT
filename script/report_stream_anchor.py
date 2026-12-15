"""Interval and answer audits for the frozen anchor experiment."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_stream_replay_qa import read,write,reader,guard,predict,stats,gold_labels,ROOT
from script_core.stream_event_anchor import ARMS,choose

ALL=(*ARMS,'M')


def load(d):
    seal=read(d/'seal.json')
    for name,h in seal['sha'].items():
        assert reader.sha(d/name)==h
    cfg=read(d/'design.json')
    rows=read(d/'routes.json')
    clauses=read(d/'clauses.json')
    assert len(rows)==seal['n']==168
    old=ROOT/cfg['base']
    q=read(d/'7b/queries.json')
    q0=read(old/'7b/queries.json')
    for uid,r in rows.items():
        bank='stream_'+r['key']
        if uid in q.get(bank,{}):
            assert q[bank][uid]['prompt']==q0[bank][uid]['prompt']
        r['marker']=clauses[uid]['marker']
    return cfg,old,rows


def comparisons(rows,data):
    out={}
    for name in ('all','before','after','without633'):
        ids=[u for u,r in rows.items() if u in data and
             (name=='all' or name==r['marker'] or (name=='without633' and u!='633'))]
        keys=[rows[u]['key'] for u in ids]
        mat=np.array([data[u] for u in ids],int)
        if mat.ndim==2:
            mat=np.repeat(mat[:,:,None],24,axis=2)
        assert mat.shape==(len(ids),len(ALL),24)
        tests={}
        for j,a in enumerate(ALL[1:],1):
            delta=mat[:,0]-mat[:,j]
            tests[a]=dict(**stats(keys,delta),gain=float((delta>0).sum()/24),loss=float((delta<0).sum()/24))
        out[name]=dict(n=len(ids),videos=len(set(keys)),totals=dict(zip(ALL,(mat.sum((0,2))/24).tolist())),
                       tests=tests)
    return out


def intervals(d):
    cfg,old,rows=load(d)
    labels={r['uid']:r for r in read(ROOT/cfg['locations'])['rows'] if not r['clock'] and r['interval']}
    jobs=read(d/'7b/queries.json')
    oldjobs=read(old/'7b/queries.json')
    records={}
    for key in sorted({r['key'] for r in rows.values()}):
        bank='stream_'+key
        with np.load(d/'scores'/f'{key}.npz') as z:
            ms=z['ms']
            for u,r in rows.items():
                if r['key']!=key:
                    continue
                sim=z[u]
                views={'M':r['old']}
                selected={}
                assert (ms[r['old']]/1000).tolist()==oldjobs[bank][u]['views']['M']
                for a in ARMS:
                    t=r['trials'][a]
                    assert t==choose(ms,sim[:,0],sim[:,1 if a=='whole' else -1],r['marker'],a)
                    owner=r['aliases'][a]
                    expected=oldjobs[bank][u]['views']['M'] if owner=='M' else jobs[bank][u]['views'][owner]
                    assert (ms[t['selected']]/1000).tolist()==expected
                    views[a]=t['selected']
                    selected[a]=[v['picked'] for v in t['links'] if v['picked'] is not None]
                if u not in labels:
                    continue
                assert labels[u]['key']==key
                lo,hi=labels[u]['interval']
                def hit(ids):
                    return [int(ms[j]) for j in ids if lo*1000<=ms[j]<=hi*1000]
                records[u]=dict(interval=[lo,hi],matches={a:hit(views[a]) for a in ALL},
                                candidate={a:hit(selected[a]) for a in ARMS},
                                n_picks={a:len(selected[a]) for a in ARMS})
    tests=comparisons(rows,{u:[bool(v['matches'][a]) for a in ALL] for u,v in records.items()})
    candidate={a:dict(hits=sum(bool(v['candidate'][a]) for v in records.values()),
                      picks=sum(v['n_picks'][a] for v in records.values())) for a in ARMS}
    write(d/'intervals.json',dict(results=tests,candidate=candidate,rows=records))
    print(tests['all']['totals'],candidate)


def answers(d):
    cfg,old,rows=load(d)
    folder=guard(d/'7b')
    baseline=guard(old/'7b')
    q=read(d/'7b/queries.json')
    source=ROOT/read(old/'design.json')['sparse']
    gold=gold_labels(ROOT/read(source/'design.json')['baseline'])
    data={}
    details={}
    for u,r in rows.items():
        bank='stream_'+r['key']
        views=q.get(bank,{}).get(u,{}).get('views',{})
        new=read(folder/f'{u}.json') if views else {}
        assert {a:v['presentation'] for a,v in new.items()}==views
        prior=read(baseline/f'{u}.json')['M']
        predictions=[prior if a=='M' else new[a] for a in [r['aliases'][k] for k in ARMS]+['M']]
        assert len({v['tokens'] for v in predictions})==1
        data[u]=[predict(pred,gold[u])==gold[u] for pred in predictions]
        details[u]=dict(key=r['key'],tokens=prior['tokens'],correct=np.mean(data[u],axis=1).tolist())
    result=comparisons(rows,data)
    hits=read(d/'intervals.json')['results']['all']['totals']
    passed=hits['direct']>hits['reverse'] and all(v['p']<.05 and v['ci'][0]>0
        for v in result['all']['tests'].values())
    write(d/'report.json',dict(complete=True,passed=passed,arms=ALL,results=result,rows=details,
         mean_tokens=float(np.mean([v['tokens'] for v in details.values()]))))
    print(result['all']['totals'],passed)


if __name__=='__main__':
    {'intervals':intervals,'answers':answers}[sys.argv[2]](Path(sys.argv[1]))
