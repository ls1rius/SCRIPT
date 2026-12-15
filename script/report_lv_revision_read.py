"""Query frozen text banks, then independently join temporal and support labels."""
from pathlib import Path
import sys,time
import numpy as np
from write_lv_revision_read import encoder,read,save,sha


def rank(mentions,cuts,chosen,sim):
    points={}
    for j,r in enumerate(mentions):
        for idx in chosen.get(r['mention'],[j]):
            for f in r['frames']:
                t=f['ms']
                if t not in points or sim[idx]>points[t]['score']:
                    points[t]=dict(ms=t,index=idx,mention=r['mention'],jpeg=f['jpeg_sha'],score=sim[idx],
                                   scene=max(c for c in cuts if c<=r['clip']))
    order=sorted(points.values(),key=lambda v:(-v['score'],v['ms']))
    assert len(order)>=16
    return order


def query(d):
    cfg=read(d/'design.json')
    seal=read(d/'seal.json')
    access=Path('workdirs/stream-replay-access-20261214-r1')
    assert sha(access/'access.json')==read(access/'seal.json')['sha']
    prior=read(access/'access.json')
    alt=Path(read(access/'design.json')['text'])
    assert sha(alt/'jobs.json')==read(alt/'seal.json')['jobs']
    jobs=read(alt/'jobs.json')
    items=[(k,jobs[k]['text'][0],v['key']) for k,v in prior.items() if v['key'] in seal]
    assert all(jobs[k]['key']==key for k,_,key in items)
    query_vectors,seconds=encoder(cfg)([v for _,v,_ in items],d/'questions.npz')
    routes={}
    for key,h in seal.items():
        path=d/(key+'.json')
        assert sha(path)==h
        data=read(path)
        folder=Path(cfg['source'])/key
        assert sha(folder/'mentions.json')==data['source']
        mentions=read(folder/'mentions.json')['mentions']
        cuts=read(folder/'sealed.json')['cuts']
        assert sha(path.with_suffix('.npz'))==data['bank']
        with np.load(path.with_suffix('.npz')) as z:
            vectors=z['a'].astype(float)
        for i,(uid,stem,video) in enumerate(items):
            if key!=video:continue
            tic=time.monotonic()
            sim=vectors@query_vectors[i]
            arms={p:rank(mentions,cuts,hist['selected'],sim) for p,hist in data['histories'].items()}
            assert all({x['ms'] for x in v}=={x['ms'] for x in arms['original']} for v in arms.values())
            routes[uid]=dict(key=key,stem=stem,index=i,similarities=sim.tolist(),arms=arms,seconds=time.monotonic()-tic)
    assert len(routes)==len(items)==24
    save(d/'routes.json',routes)
    save(d/'routing_seal.json',dict(source=sha(d/'seal.json'),sha=sha(d/'routes.json'),seconds=seconds,
                                    questions=sha(d/'questions.npz')))


def report(d):
    seal=read(d/'routing_seal.json')
    assert sha(d/'routes.json')==seal['sha'] and sha(d/'seal.json')==seal['source']
    routes=read(d/'routes.json')
    cfg=read(d/'design.json')
    labels=Path('workdirs/online-cell-capacity-20261213-r1/locations.json')
    assert sha(labels)=='d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d'
    ref={r['uid']:r for r in read(labels)['rows'] if not r['clock']}
    grades=read(Path(cfg['review'])/'report.json')['rows']
    groups={}
    for key in read(d/'seal.json'):
        data=read(d/(key+'.json'))
        rows=data['rows']
        old=[grades[r['id']] for r in rows]
        assert all(a['source']==r['mention'] and a['acts']['verified']==(r['actions']['verified']=='misread')
                   for a,r in zip(old,rows))
        results={}
        for p in data['histories']:
            edits=[g for r,g in zip(rows,old) if r['actions'][p]=='misread']
            gain=[g['id'] for g in edits if g['new'] and not g['old']]
            loss=[g['id'] for g in edits if g['old'] and not g['new']]
            n=sum(g['old'] for g in old)
            results[p]=dict(changes=len(edits),gain=gain,loss=loss,supported=n+len(gain)-len(loss),
                            drift=[g['id'] for g in edits if not g['retained']],
                            unsupported=[g['id'] for g in edits if not g['new']],
                            random_expected=n+len(edits)*(sum(g['new'] for g in old)-n)/len(rows),
                            appended=len(rows) if p=='append' else 0,
                            unsupported_append=sum(not g['new'] for g in old) if p=='append' else 0)
        c=results['combined']
        ok=c['supported']>max(c['random_expected'],*(results[k]['supported'] for k in ('original','verified','shifted'))) and not c['loss'] and not c['drift']
        groups[key]=dict(stats=results,passed=ok)
    cases={}
    for u,r in routes.items():
        assert ref[u]['key']==r['key']
        iv=ref[u]['interval']
        views={}
        for p,v in r['arms'].items():
            ts=[x['ms'] for x in v[:16]]
            scenes=sorted({x['scene'] for x in v[:16]})
            views[p]=dict(ms=ts,scenes=scenes,hits=[t for t in ts if iv and iv[0]*1000<=t<iv[1]*1000])
        for p,v in views.items():
            for k in ('ms','scenes','hits'):
                v['lost_'+k]=sorted(set(views['original'][k])-set(v[k]))
        cases[u]=dict(key=r['key'],interval=iv,views=views)
    labeled=[u for u,c in cases.items() if c['interval']]
    hit=lambda u,p:bool(cases[u]['views'][p]['hits'])
    stats={}
    for p in results:
        stats[p]=dict(hits=sum(hit(u,p) for u in labeled),
                      gain=[u for u in labeled if hit(u,p) and not hit(u,'original')],
                      loss=[u for u in labeled if not hit(u,p) and hit(u,'original')],
                      **{'lost_'+k:sum(len(c['views'][p]['lost_'+k]) for c in cases.values()) for k in ('ms','scenes','hits')})
    ok=all(v['passed'] for v in groups.values()) and not stats['combined']['loss'] and stats['combined']['hits']>max(stats[p]['hits'] for p in ('append','original'))
    save(d/'report.json',dict(groups=groups,stats=stats,cases=cases,n=len(labeled),passed=ok))
    print(len(labeled),stats,ok)


if __name__=='__main__':{'query':query,'report':report}[sys.argv[2]](Path(sys.argv[1]))
