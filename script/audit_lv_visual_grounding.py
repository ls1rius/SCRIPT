"""Compare texts by shared responses over only the observed citation bank."""
from pathlib import Path
import sys,time
import numpy as np
from report_lv_revision_read import read,save,sha,rank


def unit(x,center=False):
    a=np.array(x,dtype=float)
    if center:a-=a.mean(1,keepdims=True)
    norms=np.linalg.norm(a,axis=1,keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms<1e-10):raise ValueError('degenerate response')
    return a/norms


def query(d):
    cfg=read(d/'design.json')
    src,fmt=Path(cfg['prior']),Path(cfg['format'])
    base=read(src/'design.json')
    prior=read(src/'routes.json')
    queries=np.load(src/'questions.npz')['a']
    out={}
    costs={}
    for key,h in read(src/'seal.json').items():
        root=Path(base['source'])/key
        assert sha(src/(key+'.json'))==h
        bank=read(src/(key+'.json'))
        assert sha(root/'mentions.json')==bank['source']
        m=read(root/'mentions.json')['mentions']
        cuts=read(root/'sealed.json')['cuts']
        times=sorted({f['ms'] for row in m for f in row['frames']})
        dense=Path(base['dense'])
        path=dense/'gpu/shards/s0'/(key+'.npz')
        assert sha(path)==read(dense/'verified'/(key+'.json'))['input']
        with np.load(path) as z:
            ids=np.searchsorted(z['ts'],times)
            assert z['ts'][ids].tolist()==times
            vis=unit(z['keys'][ids])
        raw=np.load(src/(key+'.npz'))['a']
        alt=np.load(fmt/(key+'.npz'))['a'][:-4]
        n=len(m)
        assert raw.shape==alt.shape and n+24==len(raw)
        group=[u for u,r in prior.items() if r['key']==key]
        q=unit(queries[[prior[u]['index'] for u in group]])
        t=time.perf_counter()
        direct=q@vis.T
        tv=time.perf_counter()-t
        t=time.perf_counter()
        query_profile=unit(direct,True)
        docs=unit(unit(np.vstack([raw,alt]))@vis.T,True)
        tb=time.perf_counter()-t
        t=time.perf_counter()
        projections={'aligned':query_profile@docs.T,
                     'shifted':np.roll(query_profile,len(times)//2,axis=1)@docs.T}
        # Rolling the query right is equivalent to rolling each document left.
        ts=time.perf_counter()-t
        np.savez(d/(key+'.npz'),direct=direct,times=times,ids=ids,docs=docs,query=query_profile,**projections)
        t=time.perf_counter()
        for i,u in enumerate(group):
            r=out[u]=dict(key=key,index=i,visual=[times[j] for j in np.argsort(-direct[i],kind='stable')])
            for name,sim in projections.items():
                x,y=np.split(sim[i],2)
                r[name]={}
                for variant,scores in [('raw',x),('plain',np.r_[y[:n],x[n:]]),('bars',np.r_[x[:n],y[n:]]),('reverse',y)]:
                    r[name][variant]={p:[[v['ms'],v['index']] for v in rank(m,cuts,hist['selected'],scores)]
                                      for p,hist in bank['histories'].items()}
        costs[key]=dict(direct=tv,profiles=tb,dots=ts,rank_seconds=time.perf_counter()-t,n=n,
                        frames=len(times),questions=len(group),sha=sha(d/(key+'.npz')))
    save(d/'routes.json',out)
    save(d/'seal.json',dict(sha=sha(d/'routes.json'),costs=costs))


def report(d):
    cfg=read(d/'design.json')
    seal=read(d/'seal.json')
    assert seal['sha']==sha(d/'routes.json')
    ref=read(Path(cfg['prior'])/'report.json')['cases']
    text=read(Path(cfg['format'])/'orders.json')
    routes=read(d/'routes.json')
    assert set(routes)==set(text)==set(ref)
    summary={}
    passed=True
    for key,cost in seal['costs'].items():
        group=[u for u,v in routes.items() if v['key']==key]
        def hit(u,points):
            lo,hi=ref[u]['interval']
            return any(lo*1000<=t<hi*1000 for t in points)
        vis=[u for u in group if hit(u,routes[u]['visual'][:16])]
        g=summary[key]=dict(visual=vis)
        for name in ('text','aligned','shifted'):
            rows={u:text[u]['variants'] if name=='text' else routes[u][name] for u in group}
            def view(u,v,p):
                return {t for t,j in rows[u][v][p][:16]}
            overlap=sum(len(view(u,'raw','original')&view(u,'plain','original')) for u in group)
            item=g[name]=dict(overlap=overlap,slots=16*len(group))
            for v in ('raw','plain','bars','reverse'):
                stats=item[v]={}
                for p in rows[group[0]][v]:
                    hits=[u for u in group if hit(u,view(u,v,p))]
                    proposals=sum(j>=cost['n'] for u in group for t,j in rows[u][v][p][:16])
                    stats[p]=dict(hits=hits,proposals=proposals)
        passed &= g['aligned']['overlap']>g['text']['overlap']
        for v in ('raw','plain'):
            a=g['aligned'][v]
            passed &= a['append']['proposals']>0 and len(a['original']['hits'])>max(len(vis),len(g['text'][v]['original']['hits']),len(g['shifted'][v]['original']['hits']))
        print(key,'visual',len(vis))
        for name in ('text','aligned','shifted'):
            print(name,g[name]['overlap'],[(v,len(g[name][v]['original']['hits']),len(g[name][v]['combined']['hits']),g[name][v]['append']['proposals']) for v in ('raw','plain')])
    changes={}
    for v in ('raw','plain'):
        def hits(p):return {u for g in summary.values() for u in g['aligned'][v][p]['hits']}
        a,b=hits('original'),hits('combined')
        changes[v]=dict(gain=sorted(b-a),loss=sorted(a-b))
        passed &= a<b
    print(changes,passed)
    save(d/'report.json',dict(summary=summary,changes=changes,passed=passed))


if __name__=='__main__':{'query':query,'report':report}[sys.argv[2]](Path(sys.argv[1]))
