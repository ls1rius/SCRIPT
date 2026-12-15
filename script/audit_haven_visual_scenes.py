"""Question-blind visual grouping, then fixed-budget replay simulation and separate scoring."""
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import mean
import sys
import numpy as np

from script.run_qwen_comparison import guard, read, save, sha, verify, visual_scores, segment_times
from script.run_haven_paired import checked


def unit(x):
    norm = np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(norm).all() or (norm==0).any():
        raise ValueError('invalid visual vector')
    return x/norm


def load(bank):
    path=Path(bank['source'])
    assert sha(path)==bank['sha']
    with np.load(path) as z:
        times=(z['ts'].astype(float)/1000).tolist()
        images=z['keys'].astype(float)
    assert len(times)==len(images) and times==sorted(set(times))
    return times,images


def partition(bank):
    times,images=load(bank)
    frames=unit(images)
    idx={t:i for i,t in enumerate(times)}
    groups=segment_times(bank['20'])
    centroids=unit(np.stack([frames[[idx[t] for t in group]].mean(0) for group in groups]))
    drop=1-(centroids[1:]*centroids[:-1]).sum(1)
    n=len(groups)
    count=(n+3)//4
    cuts=sorted((1+np.argsort(-drop,kind='stable')[:count-1]).tolist())
    grid=[round(i*n/count) for i in range(1,count)]
    def bounds(ids):
        values=[0]+[bisect_left(times,30*i) for i in ids]+[len(times)]
        assert len(values)==count+1 and values==sorted(set(values))
        return values
    return dict(drop=drop.tolist(),visual=bounds(cuts),grid=bounds(grid),times=times,
                observed=[idx[t] for t in bank['20']])


def centered(n,center,length):
    assert 0 < length <= n
    left=max(0,min(n-length,center-length//2))
    return left,left+length


def select(times,anchor,span):
    lo,hi=span
    assert 0<=lo<=anchor<hi<=len(times) and len(times)>=50
    if hi-lo<50:
        lo,hi=centered(len(times),(lo+hi)//2,50)
    picks=np.linspace(lo,hi-1,50,dtype=int).tolist()
    if anchor not in picks:
        pos=min(range(len(picks)),key=lambda i:abs(picks[i]-anchor))
        picks[pos]=anchor
    assert len(picks)==50 and picks==sorted(set(picks)) and anchor in picks
    return dict(span=list(span),actual=[lo,hi],frames=[times[i] for i in picks])


def routes(part,raw):
    obs=part['observed']
    assert np.isfinite(raw).all()
    anchor=obs[int(np.argmax(raw[obs]))]
    times=part['times']
    n=len(times)
    arms={}
    for label in ('visual','grid'):
        bounds=part[label]
        i=bisect_right(bounds,anchor)-1
        arms[label]=select(times,anchor,bounds[i:i+2])
    lo,hi=arms['visual']['actual']
    arms['matched']=select(times,anchor,centered(n,anchor,hi-lo))
    arms['contiguous']=select(times,anchor,centered(n,anchor,50))
    t0=30*(times[anchor]//30)
    single=[t for t in times if t0<=t<t0+30]
    dense=sorted(times[i] for i in np.argsort(-raw,kind='stable')[:16])
    return dict(anchor=times[anchor],ranking=sorted([[times[i],float(raw[i])] for i in obs],
                key=lambda x:(-x[1],x[0])),arms=arms,single=single,dense=dense)


def build(d):
    root=Path(read(d/'design.json')['writer'])
    verify(root,'writer.sha')
    banks=read(root/'banks.json')
    parts={k:partition(b) for k,b in banks.items()}
    save(d/'index.json',parts)
    save(d/'index-seal.json',dict(index=sha(d/'index.json'),writer=sha(root/'writer.sha')))
    cfg=read(root/'design.json')
    cohort=Path(cfg['cohort'])
    qs=checked(cohort,'cohort.json',read(cohort/'cohort_seal.json')['cohort'])
    alt=Path(read(Path(cfg['access'])/'design.json')['text'])
    seal=read(alt/'seal.json')
    jobs=checked(alt,'jobs.json',seal['jobs'])
    assert sha(alt/'text.npz')==seal['sha']
    with np.load(alt/'text.npz') as z:
        vectors=dict(zip(z['texts'].tolist(),z['features'].astype(float),strict=True))
    folder=guard(Path(cfg['baseline'])/'7b')
    results={}
    for k,b in banks.items():
        times,images=load(b)
        assert times==parts[k]['times']
        for u,q in qs.items():
            if q['key']!=k:
                continue
            raw=visual_scores(images,np.stack([vectors[t] for t in jobs[u]['text']]))
            r=routes(parts[k],raw)
            assert r['dense']==read(folder/(u+'.json'))['M']['presentation']
            results[u]=dict(key=k,question=q['question'],**r)
    assert len(results)==276 and len(parts)==20
    save(d/'routes.json',results)
    save(d/'seal.json',{f:sha(d/f) for f in ('index.json','index-seal.json','routes.json','design.json')})


def score(d):
    seal=read(d/'seal.json')
    parts=checked(d,'index.json',seal['index.json'])
    routes=checked(d,'routes.json',seal['routes.json'])
    intervals=read(Path(checked(d,'design.json',seal['design.json'])['intervals']))
    assert len(intervals)==274 and intervals.keys()<=routes.keys()
    rows={}
    for u,item in intervals.items():
        lo,hi=item['interval']
        k=item['key']
        r=routes[u]
        assert r['key']==k and lo<hi
        ts=parts[k]['times']
        result={}
        for name,a in r['arms'].items():
            i,j=a['actual']
            assert r['anchor'] in a['frames'] and len(a['frames'])==50
            result[name]=dict(hit=any(lo<=t<hi for t in a['frames']),
                              overlap=ts[i]<hi and ts[j-1]+1>lo,length=j-i)
        rows[u]=dict(key=k,arms=result,**{a:any(lo<=t<hi for t in r[a]) for a in ('single','dense')})
    report=dict(n=len(rows),excluded=sorted(routes.keys()-rows.keys()),
                single=sum(r['single'] for r in rows.values()),dense=sum(r['dense'] for r in rows.values()))
    for name in ('visual','grid','matched','contiguous'):
        diff={u:int(r['arms']['visual']['hit'])-int(r['arms'][name]['hit']) for u,r in rows.items()}
        videos={k:sum(v for u,v in diff.items() if rows[u]['key']==k) for k in parts}
        report[name]=dict(hits=sum(r['arms'][name]['hit'] for r in rows.values()),
            overlap=sum(r['arms'][name]['overlap'] for r in rows.values()),
            samples=mean(r['arms'][name]['length'] for r in rows.values()),
            wins=list(diff.values()).count(1),losses=list(diff.values()).count(-1),net=sum(diff.values()),
            outside=sum(v for k,v in videos.items() if k!='JTa_Ue2MSwc'),
            up=sum(v>0 for v in videos.values()),down=sum(v<0 for v in videos.values()),videos=videos)
    report['signal']=all(report[k]['net']>=5 and report[k]['outside']>0 for k in ('grid','matched','contiguous')) and report['contiguous']['up']>report['contiguous']['down']
    save(d/'cases.json',rows)
    save(d/'report.json',report)
    save(d/'report-seal.json',{f:sha(d/f) for f in ('report.json','cases.json','seal.json')})
    print(report)


if __name__=='__main__':
    {'build':build,'score':score}[sys.argv[2]](Path(sys.argv[1]))
