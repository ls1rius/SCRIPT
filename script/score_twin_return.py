"""Score only after all prefix decisions are sealed."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,sys
import numpy as np
from PIL import Image
from score_twin_correspondence import read,save,sha,normalized,contrast
from write_twin_return import route


def summary(rows,meta,parents):
    parents=sorted(u for u in parents if meta[u]['evidence_intervals'])
    if not parents:return dict(n=0)
    stems=[normalized(meta[u]) for u in parents]
    branches=[rows[u+'_'+s] for u in parents for s in 'AB']
    m={p:np.array([v['hit'][p] for v in branches],dtype=int).reshape(-1,2)
       for p in branches[0]['hit']}
    out=dict(n=len(branches),parents=parents,clusters=len(set(stems)),
             hits={p:int(a.sum()) for p,a in m.items()},
             changes={p:[int((m['both']>a).sum()),int((m['both']<a).sum())] for p,a in m.items()})
    if len(set(stems))>1:
        # Each branch is half of one parental score, not a separate observation.
        tests={}
        for p in ('jump','cross','first','uniform'):
            diff=(m['both']-m[p]).sum(1)
            test=contrast(stems,np.repeat(diff[:,None],720,axis=1))
            tests[p]=dict(p=test['sign_p'],ci95=[v/2 for v in test['ci95']],mean=test['mean']/2)
        out.update(tests=tests,passed=all(v['ci95'][0]>0 and v['p']<.05 for v in tests.values())
                   and all(m['both'].sum()>m[p].sum() for p in ('outer_only','inner_only')))
    return out


def digest(im):
    return hashlib.sha256(im.tobytes()).hexdigest()


def run(d,hsr):
    cfg=read(d/'design.json')
    manifest=read(d/'manifest.json')
    sealed=read(d/'seal.json')
    assert set(sealed)==set(manifest) and len(manifest)==184
    previous=defaultdict(list)
    historical=read(hsr/'routes.json')
    src=Path(read(hsr/'design.json')['source'])
    for k,v in historical.items():
        path=src/'7b/frames'/f'{k}.npy'
        assert sha(path)==v['sha'] and k not in manifest
        for i,img in enumerate(np.load(path)):
            thumb=Image.fromarray(img).resize((56,32),Image.Resampling.BOX)
            previous[digest(thumb)].append([k,i])
    rows={}
    cost=Counter()
    groups=defaultdict(set)
    for k in sorted(manifest,key=lambda x:(manifest[x]['split'],x)):
        p=d/f'{k}.route.json'
        assert sha(p)==sealed[k]
        result=read(p)
        assert sha(d/f'{k}.json')==result['receipt']
        v=read(d/f'{k}.json')
        assert v['source']==manifest[k] and sha(d/f'{k}.npy')==v['sha']
        bank=np.load(d/f'{k}.npy')
        assert len(v['trace'])==len(bank)
        assert all(t[2]==i/4<v['source']['end'] for i,t in enumerate(v['trace']))
        assert result['choices']==route(bank)['choices']
        cost['decoded']+=v['decoded']
        cost['frames']+=len(bank)
        cost['npy']+=(d/f'{k}.npy').stat().st_size
        cost['build']+=v['seconds']
        cost['route']+=result['seconds']
        times={p:[v['trace'][i][2] for i in pair] for p,pair in result['choices'].items()}
        assert all(a<b for a,b in times.values())
        split=v['source']['split']
        groups[split].add(k[:-2])
        matches=[]
        for i,im in enumerate(bank):
            h=digest(im)
            if split=='pilot':previous[h].append([k,i])
            elif h in previous:matches.append([i,previous[h]])
        rows[k]=dict(times=times,overlap=matches)
    meta={r['pair_id']:r for r in map(json.loads,Path(cfg['metadata']).read_text().splitlines())
          if r['task']=='AIR'}
    assert groups['pilot'].isdisjoint(groups['transfer']) and len(groups['pilot'])==12
    assert groups['pilot']|groups['transfer']==set(meta)
    for k,x in rows.items():
        q=meta[k[:-2]]
        assert q['t_query']==manifest[k]['end']
        iv=q['evidence_intervals']
        if iv:
            intervals=iv[k[-1]]
            assert intervals
            x.update(intervals=intervals,hit={p:all(any(lo<=t<=hi for t in times)
                    for lo,hi in intervals) for p,times in x['times'].items()})
    exclude={k[:-2] for k,v in rows.items() if v['overlap']}
    groups['clean']=groups['transfer']-exclude
    out={k:summary(rows,meta,v) for k,v in groups.items()}
    print(cost,sorted(exclude))
    for k,v in out.items():print(k,{p:x for p,x in v.items() if p!='parents'})
    save(d/'report.json',dict(cost=cost,exclude=sorted(exclude),result=out,rows=rows))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
