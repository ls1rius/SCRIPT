"""Rebuild each input independently from its own prompt and past ordinals."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_stream_replay_qa import sources,ROOT,read,reader
from script.run_stream_probe import replay_packets

ARMS=['FA','FW','RA','RW']


def audit(d):
    qa=ROOT/read(d/'design.json')['source']
    for name,h in read(d/'seal.json').items():
        assert reader.sha(d/name)==h
    access,_,plans,_=sources(qa)
    cfg=read(access/'design.json')
    alt=ROOT/cfg['text']
    jobs=read(alt/'jobs.json')
    with np.load(alt/'text.npz') as z:
        enc=dict(zip(z['texts'].tolist(),z['features'].astype(float)))
    dense=ROOT/cfg['continuous']/'gpu'
    routing=read(d/'routing.json')
    views=read(d/'7b/queries.json')
    prompts=read(qa/'7b/queries.json')
    labels=ROOT/'workdirs/online-cell-capacity-20261213-r1/locations.json'
    assert reader.sha(labels)=='d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d'
    intervals={x['uid']:x['interval'] for x in read(labels)['rows'] if x['interval'] and not x['clock']}
    assert set(plans)==set(jobs)==set(routing) and set(intervals)<=set(routing)
    summary={a:dict(changed=0,hits=0,base_hits=0,added=0,reused=0,replay_overlap=0,
                    groups=0,unique_jpeg_bytes=0) for a in ARMS}
    details={u:{} for u in routing}
    for key in sorted({x['key'] for x in plans.values()}):
        bank='stream_'+key
        n,t,refs=replay_packets(qa/'7b/banks'/bank)
        with np.load(dense/'shards/s0'/f'{key}.npz') as z:
            keys=z['keys'].astype(float)
            assert np.array_equal(z['ts'],np.rint(np.array(t)*1000))
        keys/=np.linalg.norm(keys,axis=1,keepdims=True)
        us={u for u,x in plans.items() if x['key']==key}
        hashes={}
        cos={}
        for u in us:
            stem=' '.join(jobs[u]['text'][0].casefold().split())
            hashes[u]=hashlib.sha256(f'write1214/{key}/{stem}'.encode()).hexdigest()
            txt=np.stack([enc[x] for x in jobs[u]['text']])
            cos[u]=keys@(txt/np.linalg.norm(txt,axis=1,keepdims=True)).T
            if routing[u]['views']:
                assert views[bank][u]['prompt']==prompts[bank][u]['prompt']
                assert views[bank][u]['views']=={a:[t[i] for i in ids] for a,ids in routing[u]['views'].items()}
        for a in ARMS:
            trace=read(d/'traces'/f'{key}-{a}.json')
            original=trace['original']
            assert len(original)==len(set(original))==169
            groups=trace['groups']
            assert [sorted(u for u in us if hashes[u]==h)
                    for h in sorted(set(hashes.values()),reverse=a[0]=='R')]==groups
            cache=set()
            stat=summary[a]
            stat['groups']+=len(groups)
            for step,group in enumerate(groups):
                pending=set()
                for u in group:
                    x=trace['log'][u]
                    p=plans[u]
                    r=routing[u]
                    assert x['step']==step and x['pool_size']==169+len(cache)
                    assert r['key']==key and r['trigger']==p['trigger']
                    if p['trigger']:
                        chosen=p['M']
                        writes=set(chosen if a[1]=='A' else [w[0] for w in p['witnesses']])
                        assert writes<=set(chosen)
                        assert x['decision']=='fixed_replay' and not x['scores']
                        stat['replay_overlap']+=len(cache&set(chosen))
                    else:
                        writes=set()
                        assert x['decision']=='read_memory'
                        old=cos[u][original]
                        z=(cos[u]-old.mean(0))/old.std(0).clip(1e-10)
                        val=z[:,0]+z[:,1:].max(1)/2
                        scores={int(k):v for k,v in x['scores'].items()}
                        assert set(scores)==cache.union(original)
                        assert max(abs(val[i]-scores[i]) for i in scores)<1e-8
                        chosen=sorted(scores,key=lambda i:(-scores[i],i not in original,i))[:16]
                        assert sorted(sorted(original,key=lambda i:-scores[i])[:16])==r['base']
                        stat['reused']+=len(cache&set(chosen))
                    assert x['proposed']==sorted(writes-cache-set(original))
                    assert x['prior_hits']==sorted(cache&set(chosen))
                    assert chosen==x['selected']
                    alias=r['aliases'][a]
                    assert sorted(chosen)==(r['base'] if alias=='base' else r['views'][alias])
                    stat['changed']+=int(alias!='base')
                    pending.update(x['proposed'])
                    info=details[u][a]=dict(step=step,changed=alias!='base',prior_hits=x['prior_hits'])
                    if u in intervals:
                        lo,hi=intervals[u]
                        for name,ids in [('base_hits',r['base']),('hits',chosen)]:
                            info[name]=int(any(lo<=t[i]<hi for i in ids))
                            stat[name]+=info[name]
                cache.update(pending)
            assert cache.isdisjoint(original)
            stat['added']+=len(cache)
            stat['unique_jpeg_bytes']+=sum(refs[i][-1] for i in cache)
    assert len(intervals)==1089 and len(details)==1096
    with (d/'audit.json').open('x') as f:
        json.dump(dict(summary=summary,details=details),f,indent=2)
    print(summary)

if __name__=='__main__':
    audit(Path(sys.argv[1]))
