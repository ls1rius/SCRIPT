"""Post-hoc decision audit, scoring only after the counterfactual routes are sealed."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.report_stream_writeback import read,ROOT,sources,guard,gold_labels,predict,reader,contrast


def put(path,obj):
    import json
    with path.open('x') as f:
        json.dump(obj,f,indent=2)


def margin(record):
    a,b=sorted(record['original'],reverse=True)[:2]
    return a-b


def plan(d):
    src=ROOT/read(d/'design.json')['source']
    qa=ROOT/read(src/'design.json')['source']
    _,s,_,reuse=sources(qa)
    old,dense,new=[guard(p/'7b') for p in (s,qa,src)]
    routes=read(src/'routing.json')
    log={}
    for u,r in routes.items():
        if r['trigger']:
            b=read(dense/f'{u}.json')['M']
        else:
            b=reuse[u].get('M') or read(old/f'{u}.json')['M']
        prev=margin(b)
        responses=read(new/f'{u}.json') if r['views'] else {}
        responses['base']=b
        decisions={}
        for a,owner in r['aliases'].items():
            curr=margin(responses[owner])
            decisions[a]=dict(changed=owner!='base',base=prev,revised=curr,gate=owner!='base' and prev<=1,
                              compare=owner!='base' and curr>prev,owner=owner)
        log[u]=dict(key=r['key'],decisions=decisions,tokens=b['tokens'],
                    logits={k:v['original'] for k,v in responses.items()})
    put(d/'plan.json',log)
    put(d/'seal.json',dict(sha=reader.sha(d/'plan.json')))


def evaluate(d,policy,log,labels,ref):
    keys=[]
    details={}
    arrays=[]
    costs=[]
    flags=[]
    for u,r in log.items():
        keys.append(r['key'])
        votes={a:(predict(dict(original=v,image_tokens=1344),labels[u])==labels[u]).astype(int)
               for a,v in r['logits'].items()}
        base=votes['base']
        sides=[]
        calls=[]
        decisions=[]
        details[u]={}
        for order in 'FR':
            a=order+policy
            f=r['decisions'][a]
            revised=votes[f['owner']]
            x=ref['rows'][u][a]
            assert np.isclose(x['correct'],revised.mean()) and np.isclose(ref['rows'][u]['base'],base.mean())
            sides.append([base,revised,revised if f['gate'] else base,revised if f['compare'] else base])
            calls.append([1,1,1+f['gate'],1+f['changed']])
            decisions.append([f['changed'],f['gate']])
            group='tie' if min(f['base'],f['revised'])==0 else 'both_high' if min(f['base'],f['revised'])>1 else 'unique_low'
            delta=revised-base
            details[u][order]=dict(group=group,gain=float((delta>0).mean()),loss=float((delta<0).mean()),
                                   same_interval='hits' in x and x['base_hits']==x['hits'])
        flags.append(decisions)
        arrays.append(sides)
        costs.append(calls)
    mat=np.asarray(arrays).transpose(2,0,1,3)
    assert mat.shape==(4,1096,2,24)
    costs=np.array(costs)
    prices=np.array([r['tokens'] for r in log.values()])[:,None,None]
    flags=np.array(flags)
    rng=np.random.default_rng(12142026)
    random=np.zeros(50000)
    delta=(mat[1]-mat[0]).sum(axis=2)
    for key in sorted(set(keys)):
        for side in range(2):
            ix=(np.array(keys)==key)&flags[:,side,0]
            k=int(flags[ix,side,1].sum())
            if not k:continue
            v=delta[ix,side]
            if k==len(v):
                random+=v.sum()
            else:
                for a in range(0,len(random),1000):
                    idx=np.argpartition(rng.random((1000,len(v))),k-1,axis=1)[:,:k]
                    random[a:a+1000]+=v[idx].sum(1)
    net=(mat[2]-mat[0]).sum()
    p=float((1+(random>=net).sum())/(len(random)+1))
    breakdown={}
    for k in ('tie','unique_low','both_high'):
        rows=[r for x in details.values() for r in x.values() if r['group']==k]
        breakdown[k]=dict(gain=sum(r['gain'] for r in rows)/2,loss=sum(r['loss'] for r in rows)/2,
                          same_loss=sum(r['loss'] for r in rows if r['same_interval'])/2)
    assert np.isclose(sum(x['loss'] for x in breakdown.values()),ref['tests'][policy+'_base']['loss'])
    tests={name:contrast(keys,mat[2],mat[j]) for j,name in enumerate(('base','fixed'))}
    result=dict(arms=['base','fixed','gate','compare'],totals=(mat.sum((1,2,3))/48).tolist(),
                by_order=(mat.sum((1,3))/24).tolist(),mean_calls=costs.mean((0,1)).tolist(),
                mean_tokens=(costs*prices).mean((0,1)).tolist(),breakdown=breakdown,tests=tests,
                random_net=float(random.mean()/48),random_p=p,passed=p<.05 and all(x['passed'] for x in tests.values()))
    print(policy,result['totals'],breakdown,p)
    return dict(**result,rows=details)


def score(d):
    src=ROOT/read(d/'design.json')['source']
    assert reader.sha(d/'plan.json')==read(d/'seal.json')['sha']
    log=read(d/'plan.json')
    qa=ROOT/read(src/'design.json')['source']
    _,s,_,_=sources(qa)
    labels=gold_labels(ROOT/read(s/'design.json')['baseline'])
    ref=read(src/'report.json')
    put(d/'report.json',{a:evaluate(d,a,log,labels,ref) for a in 'WA'})


if __name__=='__main__':
    {'plan':plan,'score':score}[sys.argv[2]](Path(sys.argv[1]))
