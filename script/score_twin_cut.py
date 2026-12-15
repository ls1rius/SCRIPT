"""Annotation-only audit after source time decisions are immutable."""
from score_twin_correspondence import sources,normalized,read,sha,save,Path,sys,np,contrast
from collections import Counter


def hit(times,intervals,shift):
    return int(all(any(lo+shift-1e-8<=t<=hi+shift+1e-8 for t in times) for lo,hi in intervals))


def score(d):
    cfg=read(d/'design.json')
    src=Path(cfg['source'])
    _,_,_,meta=sources(src)
    cases=read(src/'7b/cases.json')
    rows={}
    seals=read(d/'seal.json')
    assert len(seals)==284
    count=Counter()
    for key,digest in seals.items():
        p=d/f'{key}.json'
        assert sha(p)==digest
        r=read(p)
        path=Path(r['path'])
        assert sha(path)==r['sha']
        count['bytes']+=path.stat().st_size
        count['compute']+=r['compute']
        if r['seek'] is not None:
            count['new']+=1
            count['seconds']+=r['seek']
            count['decoded']+=len(r['pts'])
        c=cases[key]
        q=meta[key[:-2]]
        assert max(c['times'])<q['t_query'] and r['times']['X']==[c['times'][i] for i in c['arms']['X']]
        assert r['pts'][-1][-1]<q['t_query']
        intervals=q['evidence_intervals']
        if not intervals:continue
        iv=intervals[key[-1]]
        assert iv
        x=r['times']
        s={str(k):{m:hit(a,iv,k/24) for m,a in x.items()} for k in (0,-1,1)}
        uniform=sum(hit([t[-1],r['other']],iv,0) for t in r['pts'][-7:-1])/6
        rows[key]=dict(hits=s,uniform=uniform,intervals=iv,times=x,task=q['task'],
                       tick=r['ticks']['pre'],query_time=q['t_query'])
    result={}
    for task in ['HSR','EOR']:
        ids=sorted(k[:-2] for k,v in rows.items() if k.endswith('_A') and v['task']==task)
        assert len(ids)*2==sum(v['task']==task for v in rows.values())
        keys=[normalized(meta[u]) for u in ids]
        group=[rows[u+'_'+s] for u in ids for s in 'AB']
        expected=sum(x['uniform'] for x in group)
        totals={}
        for shift in ['0','-1','1']:
            m={p:np.array([r['hits'][shift][p] for r in group]).reshape(-1,2)
               for p in group[0]['times']}
            totals[shift]={p:int(v.sum()) for p,v in m.items()}
            if shift!='0':continue
            tests={p:contrast(keys,np.repeat((m['pre']-m[p]),360,axis=1)) for p in ['X','middle','late']}
            gains={p:[int((m['pre']>v).sum()),int((m['pre']<v).sum())] for p,v in m.items()}
        result[task]=dict(n=len(group),clusters=len(set(keys)),hits=totals,expected=expected,
            tick=Counter(x['tick'] for x in group),gains=gains,tests=tests,
            exclude={p:sum(rows[u+'_'+s]['hits']['0'][p] for u in ids if u!='twinpast_0168' for s in 'AB') for p in m},
            duplicate={p:sum(x['times'][p][0]==x['times'][p][1] for x in group) for p in m},
            end={p:sum(any(t==b for t in x['times'][p] for a,b in x['intervals']) for x in group) for p in m},
            passed=all(t['ci95'][0]>0 and t['sign_p']<.05 for t in tests.values()) and totals['0']['pre']>expected)
        print(task,result[task])
    print(count)
    save(d/'report.json',dict(count=count,result=result,rows=rows))


if __name__=='__main__':
    score(Path(sys.argv[1]))
