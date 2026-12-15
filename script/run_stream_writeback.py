"""Re-evaluate changed visual inputs; never route using labels or QA results."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_stream_replay_qa import sources, read, write, reader, guard, prepare, ROOT
from script.run_lv_expand import Expanded
from script_core.stream_reuse import order_groups, score_pool, rank, scan


def build(d):
    qa=ROOT/read(d/'design.json')['source']
    access,sparse,plans,reuse=sources(qa)
    cfg=read(access/'design.json')
    alt=ROOT/cfg['text']
    src=ROOT/cfg['sparse']
    dense=ROOT/cfg['continuous']/'gpu'
    guard(qa/'7b')
    old=guard(sparse/'7b')
    prompts=read(qa/'7b/queries.json')
    spec=read(alt/'seal.json')
    assert reader.sha(alt/'jobs.json')==spec['jobs'] and reader.sha(alt/'text.npz')==spec['sha']
    jobs=read(alt/'jobs.json')
    with np.load(alt/'text.npz') as z:
        enc=dict(zip(z['texts'].tolist(),z['features'].astype(float)))
    orders=read(alt/'orders.json')
    out={}
    banks={}
    audit={}
    ref=None
    traces=d/'traces'
    traces.mkdir()
    for key,meta in read(src/'sealed.json')['results'].items():
        us=sorted(u for u,r in plans.items() if r['key']==key)
        if not us:
            continue
        bank='stream_'+key
        path=src/'states'/key
        feature=dense/'shards/s0'/f'{key}.npz'
        assert reader.sha(path)==meta['sha']
        assert reader.sha(feature)==read(dense.parent/'verified'/f'{key}.json')['input']
        stored=Expanded.restore(path.read_bytes())
        original={stored.images.ordinal(i) for i in range(169)}
        assert len(original)==169
        with np.load(feature) as z:
            keys=z['keys']
            ts=z['ts'].astype(float)/1000
        assert all(stored.evidence(i)[-768:]==keys[i].tobytes() for i in original)
        assert np.array_equal(np.rint(ts*1000),stored.records()['ms'])
        def scores(u,pool):
            return score_pool(keys,original,pool,np.stack([enc[t] for t in jobs[u]['text']]))
        def times(indices):
            return sorted(ts[i] for i in indices)
        groups=order_groups(key,{u:jobs[u]['text'][0] for u in us})
        rows={}
        for u in us:
            q=prompts[bank][u]
            assert q['views']['M']==times(plans[u]['M']) and q['prompt'].split('\n(A) ')[0].strip()==jobs[u]['text'][0]
            base=rank(scores(u,original),original)
            assert base==[sorted(original)[j] for j in orders[u]['arms']['M']],u
            previous=reuse[u].get('M') or read(old/f'{u}.json')['M']
            assert times(base[:16])==previous['presentation']
            if ref is None:
                ref=dict(uid='anchor',times=previous['presentation'],raw=previous['raw'])
                out.setdefault(bank,{})['anchor']=dict(prompt=q['prompt'],views=dict(matched=ref['times']))
            rows[u]=dict(key=key,trigger=plans[u]['trigger'],base=sorted(plans[u]['M'] if plans[u]['trigger'] else base[:16]),
                         views={},aliases={})
        for order,seq in [('F',groups),('R',groups[::-1])]:
            for policy in ('A','W'):
                arm=order+policy
                log={}
                for u,item in scan(seq,original,plans,scores,policy):
                    log[u]=item
                    r=rows[u]
                    selected=sorted(item['selected'])
                    alias='base' if selected==r['base'] else next((k for k,v in r['views'].items() if v==selected),arm)
                    r['aliases'][arm]=alias
                    if alias==arm:
                        r['views'][arm]=selected
                write(traces/f'{key}-{arm}.json',dict(original=sorted(original),groups=seq,log=log))
        for u,r in rows.items():
            if r['views']:
                out.setdefault(bank,{})[u]=dict(prompt=prompts[bank][u]['prompt'],
                    views={a:times(ids) for a,ids in r['views'].items()})
            audit[u]=r
        if bank in out:
            banks[bank]=qa/'7b/banks'/bank
            assert banks[bank].resolve()==(dense/'tapes'/key).resolve()
    assert len(audit)==1096 and sum(r['trigger'] for r in audit.values())==278
    write(d/'routing.json',audit)
    write(d/'seal.json',{str(p.relative_to(d)):reader.sha(p) for p in [d/'routing.json',*traces.glob('*.json')]})
    prepare(d,out,banks,ref)
    print('items',sum(map(len,out.values())),'views',sum(len(x['views']) for g in out.values() for x in g.values()))

if __name__=='__main__':
    build(Path(sys.argv[1]))
