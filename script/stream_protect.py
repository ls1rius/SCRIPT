"""Single-pointer interventions and retrospective attribution on closed traces."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, obj):
    with p.open('x') as f:
        json.dump(obj, f, indent=2)


def variants(original, incoming, scores, ts, features):
    if len(original) != 16 or len(set(original)) != 16 or incoming in original:
        raise ValueError('expected 16 distinct originals and one novel frame')
    ids = original + [incoming]
    vectors = features[ids]
    x = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cosine = x @ x.T
    delta = np.abs(ts[ids, None] - ts[None, ids])
    np.fill_diagonal(cosine, -np.inf)
    np.fill_diagonal(delta, np.inf)
    metrics = {idx:dict(rank=-scores[idx], visual=float(cosine[i].max()),
                        temporal=-float(delta[i].min()),
                        visual_partner=ids[cosine[i].argmax()],
                        temporal_partner=ids[delta[i].argmin()])
               for i,idx in enumerate(original)}
    victims = {k:max(original,key=lambda i:(metrics[i][k],-scores[i],i))
               for k in ('rank','visual','temporal')}
    return metrics,victims


def plan(d):
    cfg=read(d/'design.json')
    src=Path(cfg['source'])
    dense=Path(cfg['features'])
    trace_hashes=read(src/'seal.json')
    for name,h in trace_hashes.items():
        assert sha(src/name)==h
    routes=read(src/'routing.json')
    sealed={}
    for key in sorted({r['key'] for r in routes.values()}):
        features=dense/'gpu/shards/s0'/f'{key}.npz'
        assert sha(features)==read(dense/'verified'/f'{key}.json')['input']
        with np.load(features) as z:
            ts=z['ts'].astype(float)/1000
            x=z['keys'].astype(float)
        pack={}
        for arm in ('FA','RA','FW','RW'):
            trace=read(src/'traces'/f'{key}-{arm}.json')
            prior=defaultdict(list)
            out={}
            for step,group in enumerate(trace['groups']):
                for u in group:
                    a=routes[u]
                    rec=trace['log'][u]
                    assert a['key']==key and rec['step']==step
                    base=a['base']
                    active=not a['trigger']
                    selected=rec['selected']
                    extra=[i for i in selected if i not in base]
                    assert all(i in prior for i in extra)
                    assert len(base)==len(selected)==16
                    item=dict(base=base, active=active, actual=selected, step=step,
                              donors={i:prior[i].copy() for i in prior} if active else {},
                              incoming=extra, dropped=sorted(set(base)-set(selected)))
                    if extra:
                        scores={int(k):v for k,v in rec['scores'].items()}
                        assert set(scores)==set(prior)|set(trace['original'])
                        item['metrics'],item['victims']=variants(base,extra[0],scores,ts,x)
                        assert item['victims']['rank'] in item['dropped']
                    out[u]=item
                for u in group:
                    rec=trace['log'][u]
                    if routes[u]['trigger']:
                        for idx in rec['proposed']:
                            prior[idx].append(u)
            pack[arm]=out
        p=d/f'{key}.json'
        save(p,dict(arms=pack,times=ts.tolist()))
        sealed[p.name]=sha(p)
    save(d/'seal.json',sealed)


def paired(keys, values):
    result=inference(keys,values)
    for k in ['net','pp','equal_video_pp']:
        result[k]/=2
    for k in ['ci','equal_ci','leave_one_range']:
        result[k]=[v/2 for v in result[k]]
    verify(keys,values,2,result)
    return result


def report(d):
    cfg=read(d/'design.json')
    labels=Path(cfg['labels'])
    assert sha(labels)=='d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d'
    intervals={x['uid']:x['interval'] for x in read(labels)['rows'] if x['interval'] and not x['clock']}
    expected=read(Path(cfg['source'])/'audit.json')['summary']
    data=defaultdict(dict)
    for name,h in read(d/'seal.json').items():
        assert sha(d/name)==h
        pack=read(d/name)
        times=pack['times']
        for arm,rows in pack['arms'].items():
            for u,r in rows.items():
                if u not in intervals:
                    continue
                lo,hi=intervals[u]
                def evidence(indices):
                    return [int(i) for i in indices if lo<=times[int(i)]<hi]
                old=evidence(r['base'])
                pool=evidence(r['donors'])
                new=evidence(r['incoming'])
                assert set(new)<=set(pool)
                record=dict(key=Path(name).stem, active=r['active'], old=old,
                            reachable=pool, reused=new, removed=evidence(r['dropped']),
                            sources={i:r['donors'][str(i)] for i in pool})
                has=dict(base=int(bool(old)), actual=int(bool(evidence(r['actual']))))
                for k in ('rank','visual','temporal'):
                    ids=set(r['base'])
                    if r['incoming']:
                        ids.remove(r['victims'][k])
                        ids.add(r['incoming'][0])
                    assert len(ids)==16
                    has[k]=int(bool(evidence(ids)))
                record['has']=has
                data[arm][u]=record
    summary={}
    for a,rows in data.items():
        assert set(rows)==set(intervals)
        group=list(rows.values())
        hits={k:sum(r['has'][k] for r in group) for k in group[0]['has']}
        assert hits['actual']==expected[a]['hits'] and hits['base']==expected[a]['base_hits']
        missed=[r for r in group if r['active'] and not r['old']]
        summary[a]=dict(hits=hits,eligible_misses=len(missed),
                        available=sum(bool(r['reachable']) for r in missed),
                        gained=sum(bool(r['reused']) for r in missed),
                        loss={k:sum(bool(r['old']) and not r['has'][k] for r in group) for k in hits},
                        gain={k:sum(not r['old'] and r['has'][k] for r in group) for k in hits})
    tests={}
    for pol in 'AW':
        tests[pol]={}
        for cmp in ['rank','temporal','base','actual']:
            keys=[]
            change=[]
            for u in sorted(intervals):
                pair=[data[o+pol][u] for o in 'FR']
                keys.append(pair[0]['key'])
                change.append([r['has']['visual']-r['has'][cmp] for r in pair])
            deltas=np.array(change)
            result=paired(keys,deltas.sum(1))
            result['net_by_order']=deltas.sum(0).tolist()
            tests[pol][cmp]=result
    passed=all(t['p']<.05 and t['ci'][0]>0 and min(t['net_by_order'])>0
               for t in [tests['A']['rank'],tests['A']['temporal']])
    save(d/'report.json',dict(summary=summary,tests=tests,passed=passed,rows=data))
    print(summary,passed)


if __name__=='__main__':
    {'plan':plan,'report':report}[sys.argv[2]](Path(sys.argv[1]))
