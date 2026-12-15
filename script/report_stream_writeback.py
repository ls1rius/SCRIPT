"""Score sealed causal writeback traces, averaging two orders within each video."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_stream_replay_qa import sources,read,reader,ROOT,guard,gold_labels,predict
from script.report_stream_probe import inference,verify


def contrast(keys,x,y):
    delta=x.astype(int)-y.astype(int)
    assert delta.shape==(len(keys),2,24)
    sums=delta.sum((1,2))
    stats=inference(keys,sums)
    for k in ('net','pp','equal_video_pp'):
        stats[k]/=48
    for k in ('ci','equal_ci','leave_one_range'):
        stats[k]=[z/48 for z in stats[k]]
    verify(keys,sums,48,stats)
    orders=(delta.sum((0,2))/24).tolist()
    stats.update(order_net=orders,gain=float((delta>0).sum()/48),loss=float((delta<0).sum()/48),
                 passed=bool(stats['ci'][0]>0 and stats['p']<.05 and min(orders)>0))
    return stats


def report(d):
    qa=ROOT/read(d/'design.json')['source']
    _,s,plans,reuse=sources(qa)
    old=guard(s/'7b')
    dense=guard(qa/'7b')
    new=guard(d/'7b')
    gold=gold_labels(ROOT/read(s/'design.json')['baseline'])
    audit=read(d/'audit.json')
    route=read(d/'routing.json')
    for name,h in read(d/'seal.json').items():
        assert reader.sha(d/name)==h
    jobs={u:r for bank in read(d/'7b/queries.json').values() for u,r in bank.items()}
    assert set(jobs)=={u for u,r in route.items() if r['views']}|{'anchor'}
    assert len(route)==len(plans)==1096
    rows={}
    keys=[]
    tokens=[]
    scores={name:[] for name in ['base','A','W']}
    for u,r in route.items():
        keys.append(r['key'])
        if r['trigger']:
            b=read(dense/f'{u}.json')['M']
        else:
            b=reuse[u].get('M') or read(old/f'{u}.json')['M']
        tokens.append(b['tokens'])
        calls=read(new/f'{u}.json') if r['views'] else {}
        assert set(calls)==set(r['views'])
        assert all(z['tokens']==b['tokens'] and z['presentation']==jobs[u]['views'][k] for k,z in calls.items())
        calls['base']=b
        credit={a:predict(z,gold[u])==gold[u] for a,z in calls.items()}
        scores['base'].append([credit['base']]*2)
        result=dict(base=float(credit['base'].mean()),key=r['key'],trigger=r['trigger'])
        for policy in ('A','W'):
            value=[]
            for order in 'FR':
                a=order+policy
                alias=r['aliases'][a]
                diff=credit[alias].astype(int)-credit['base'].astype(int)
                result[a]=dict(correct=float(credit[alias].mean()),gain=float((diff>0).mean()),
                               loss=float((diff<0).mean()),alias=alias,**audit['details'][u][a])
                value.append(credit[alias])
            scores[policy].append(value)
        rows[u]=result
    data={k:np.array(v) for k,v in scores.items()}
    totals={k:(v.sum((0,2))/24).tolist() for k,v in data.items()}
    np.testing.assert_allclose(totals['base'],[502+2/3]*2)
    tests={a+'_'+b:contrast(keys,data[a],data[b]) for a,b in [('W','base'),('W','A'),('A','base')]}
    result=dict(complete=True,totals=totals,mean_tokens=float(np.mean(tokens)),tests=tests,
        passed=tests['W_base']['passed'] and tests['W_A']['passed'],rows=rows)
    with (d/'report.json').open('x') as f:
        json.dump(result,f,indent=2)
    print(totals,tests)

if __name__=='__main__':
    report(Path(sys.argv[1]))
