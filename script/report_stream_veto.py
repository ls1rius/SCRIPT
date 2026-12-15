"""Join the sealed veto decisions to already measured exact views."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.report_stream_writeback import read,ROOT,sources,gold_labels,predict,reader,contrast
from script.run_stream_replay_qa import write

ARMS=('base','always','specific','absolute','shift')


def report(d):
    cfg=read(d/'design.json')
    assert reader.sha(d/'plan.json')==read(d/'seal.json')['sha']
    plan=read(d/'plan.json')
    src=ROOT/cfg['source']
    prev=ROOT/cfg['sealed_qa']
    assert reader.sha(prev/'plan.json')==read(prev/'seal.json')['sha']
    qa=read(prev/'plan.json')
    ref=read(src/'report.json')
    _,s,_,_=sources(ROOT/read(src/'design.json')['source'])
    gold=gold_labels(ROOT/read(s/'design.json')['baseline'])
    assert set(qa)==set(plan)==set(ref['rows'])
    result={}
    for policy in 'WA':
        keys=[]
        strata=defaultdict(list)
        trace={}
        for u,r in plan.items():
            key=r['key']
            keys.append(key)
            old=qa[u]
            assert key==old['key']
            credit={k:(predict(dict(original=y,image_tokens=1344),gold[u])==gold[u]).astype(int)
                    for k,y in old['logits'].items()}
            base=credit['base']
            trace[u]={}
            for order in 'FR':
                a=order+policy
                v=r['arms'][a]
                owner=old['decisions'][a]['owner']
                assert owner==v.get('alias','base')
                changed=credit[owner]
                assert np.isclose(changed.mean(),ref['rows'][u][a]['correct'])
                scores=dict(base=base,always=changed)
                for arm in ARMS[2:]:
                    scores[arm]=base if v['n'] and v[arm]['veto'] else changed
                trace[u][order]={k:x.tolist() for k,x in scores.items()}
                if v['n']:
                    strata[key,order,v['n']].append((int((base-changed).sum()),v['specific']['veto']))
        scores={k:np.array([[r[o][k] for o in 'FR'] for r in trace.values()]) for k in ARMS}
        assert all(x.shape==(1096,2,24) for x in scores.values())
        rng=np.random.default_rng(12142026)
        null=np.zeros(50000,dtype=int)
        movable=effective=active=0
        for vals in strata.values():
            gains,flags=zip(*vals)
            k=sum(flags)
            active+=k
            if k==0:continue
            if k==len(vals):
                null+=sum(gains)
                continue
            movable+=1
            effective+=int(len(set(gains))>1)
            for lo in range(0,len(null),1000):
                j=np.argpartition(rng.random((1000,len(vals))),k-1,axis=1)[:,:k]
                null[lo:lo+1000]+=np.array(gains)[j].sum(1)
        diff=int((scores['specific']-scores['always']).sum())
        rand=dict(strata=len(strata),movable=movable,effective=effective,vetoes=active,
                  total=sum(map(len,strata.values())),observed=diff/48,expected=float(null.mean()/48),
                  p=float((1+(null>=diff).sum())/(len(null)+1)))
        tests={k:contrast(keys,scores['specific'],v) for k,v in scores.items() if k!='specific'}
        stats={}
        mask=np.array(keys)!='f8DKD78BrQA'
        for k,v in scores.items():
            delta=v-scores['base']
            stats[k]=dict(mean=float(v.sum()/48),totals=(v.sum((0,2))/24).tolist(),
                          other_n=int(mask.sum()),other_total=float(v[mask].sum()/48),
                          gain=float((delta>0).sum()/48),loss=float((delta<0).sum()/48),
                          vetoes=sum(int(bool(r['arms'][o+policy]['n']) and r['arms'][o+policy][k]['veto'])
                                     for o in 'FR' for r in plan.values()) if k in ARMS[2:] else None)
        assert np.allclose(stats['always']['totals'],ref['totals'][policy])
        assert np.allclose(stats['base']['totals'],ref['totals']['base'])
        passed=rand['p']<.05 and all(t['passed'] for t in tests.values()) and stats['specific']['loss']<stats['always']['loss']
        print(policy,rand,stats,passed)
        result[policy]=dict(tests=tests,stats=stats,random=rand,passed=passed,trace=trace)
    write(d/'report.json',result)


if __name__=='__main__':
    report(Path(sys.argv[1]))
