"""Structural what-if comparisons. Abstract states are not visual annotations."""
from dataclasses import replace,asdict
from pathlib import Path
import sys,time
import numpy as np
from PIL import Image
from write_stream_ocr import read,save,sha
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script_core.stream_revision import Observation
from script_core.stream_endpoint_links import EndpointHistory
from script.run_twin_linked_qa import sources


def trial(a,b,mode):
    t=b.known+1
    h=EndpointHistory()
    h.observe(a)
    second=h.observe(b,replay=True)
    assert not h.links(t-1) and h.current(t-1)=={0:a}
    head=h.decide(0,second,'change',t)
    initial=h.snapshot(t),h.links(t),h.current(t)
    assert len(initial[1])==1
    expected=[a,b]
    if mode=='withdraw':
        h.undo(head,t+2)
        expected.pop()
    else:
        earlier=mode!='later_instance'
        orig=a if earlier else b
        delta={'description':b.description} if mode=='equal' else {'entity':'other'}
        alt=replace(orig,source=orig.source+'#hypothesis',known=t+1,**delta)
        ev=h.observe(alt,replay=True)
        reason={'equal':'misread','pending':'unresolved'}.get(mode,'instance')
        revision=h.decide(0 if earlier else head,ev,reason,t+2)
        if mode!='pending':
            expected[int(not earlier)]=alt
    now=t+2
    # An endpoint remains present after a corrected reading. A withdrawn
    # endpoint is absent. Cascade hides a later observation upon earlier edit.
    current=h.current(now)
    live=bool(h.links(now))
    target=mode=='pending'
    keep=b in current.values()
    cascade=[o for o in current.values() if a in current.values() or o.start!=b.start]
    outcome=dict(keep_stale=int(keep and not target),
                 cascade_endpoint_loss=len(set(expected)-set(cascade)),
                 link_error=int(live!=target),
                 endpoint_error=len(set(expected)^set(current.values())))
    assert not (outcome['link_error'] or outcome['endpoint_error'])
    views={str(k):[asdict(r) for r in h.links(k,audit=True)] for k in (t-1,t,t+1,now)}
    for o in expected:
        assert list(h.current(now,at=o.start).values())==[o]
        assert not h.current(now,at=o.end)
    if mode not in ('withdraw','pending'):
        now+=1
        h.undo(revision,now)
        assert set(h.current(now).values())=={a,b} and len(h.links(now))==1
        views[str(now)]=[asdict(r) for r in h.links(now,audit=True)]
    assert initial==(h.snapshot(t),h.links(t),h.current(t))
    return dict(outcome=outcome,views=views,history=[[asdict(o) for o in seq] for seq in h.snapshot(now)])


def main(d):
    cfg=read(d/'design.json')
    src=Path(cfg['source'])
    bank=Path(cfg['bank'])
    _,_,_,meta=sources(bank)
    cases=read(bank/'7b/cases.json')
    plan=read(src/'plan.json')
    out={}
    seconds=0
    for i,r in enumerate(read(src/'review.json')['rows']):
        if r['label']!='A':continue
        k=r['key']
        path=bank/'7b/frames'/(k+'.npy')
        assert sha(path)==plan[k]['sha']
        pixels=np.load(path)
        q=round(meta[k[:-2]]['t_query']*1000)
        endpoints=[]
        for j,m in enumerate(r['indices']):
            photo=src/'review'/f'{i}-{j}.png'
            assert np.array_equal(pixels[m],np.asarray(Image.open(photo)))
            ms=round(cases[k]['times'][m]*1000)
            assert ms+1<=q
            endpoints.append(Observation(f'{k}/{m}/{sha(photo)}','scene','event','candidate',
                                         f'state-{j}',ms,ms+1,ms+1 if j==0 else q))
        tic=time.monotonic()
        traces={mode:trial(*endpoints,mode) for mode in ('early_instance','equal','later_instance','pending','withdraw')}
        seconds+=time.monotonic()-tic
        out[i]=dict(key=k,query=q,traces=traces)
    outcomes=[r['outcome'] for o in out.values() for r in o['traces'].values()]
    summary=dict(pairs=len(out),branches=len({o['key'] for o in out.values()}),trials=len(outcomes),
                 seconds=seconds,**{k:sum(v[k] for v in outcomes) for k in outcomes[0]})
    print(summary)
    save(d/'report.json',dict(summary=summary,cases=out))


if __name__=='__main__':main(Path(sys.argv[1]))
