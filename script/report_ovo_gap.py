"""Post-seal audit of within-scan historical-support discrimination."""
from pathlib import Path
import sys
import itertools
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.stream_ovo_gap import read,sha,put

ARMS=('pair','peak','sparse','time','average')


def flips(values):
    def sums(x):
        a=np.array([0.])
        for v in x:
            a=np.r_[a+v,a-v]
        return a
    a=sums(values[::2])
    b=np.sort(sums(values[1::2]))
    t=abs(sum(values))-1e-10
    if t<=0:
        return 1.
    counts=np.searchsorted(b,-t-a,side='right')+len(b)-np.searchsorted(b,t-a,side='left')
    return float(counts.sum()/(len(a)*len(b)))


def stats(data):
    if not data:
        return None
    scores=np.array([[v[k] for k in ARMS] for v in data])
    rng=np.random.default_rng(12142026)
    draws=rng.integers(len(data),size=(10000,len(data)))
    unit=scores[draws].mean(1)
    result=dict(n_scans=len(scores),mean=dict(zip(ARMS,scores.mean(0).tolist())),
                ci=dict(zip(ARMS,np.quantile(unit,[.025,.975],axis=0).T.tolist())),tests={})
    for j in range(1,len(ARMS)):
        diff=scores[:,0]-scores[:,j]
        result['tests'][ARMS[j]]=dict(mean=float(diff.mean()),p=flips(diff),
            ci=np.quantile(unit[:,0]-unit[:,j],[.025,.975]).tolist())
    result['passed']=bool(result['ci']['pair'][0]>.5 and all(
        result['tests'][arm]['ci'][0]>0 and result['tests'][arm]['p']<.05
        for arm in ('peak','sparse','time')))
    return result


def inspect(root,mode):
    d=root/mode
    for name,digest in read(d/'seal.json').items():
        assert sha(d/name)==digest
    scans={}
    for k,h in read(d/'vision.json').items():
        p=d/(Path(k).stem+'.json')
        assert sha(p)==h
        r=read(p)
        assert sha(p.with_suffix('.npy'))==r['sha']
        scans[k]=dict(mode=mode,scan=Path(k).stem.split('-hm3d-')[-1],
            video_sha=r['video_sha'],frames={x['rgb_sha'] for x in r['frames']},
            keys=np.load(p.with_suffix('.npy')).astype(float))
    return scans


def collisions(root,mode):
    prior=Path(read(root/'design.json')['prior'])
    known={r['sha'] for r in map(json.loads,(prior/'headers.jsonl').read_text().splitlines()) if 'sha' in r}
    names=['stream-source-audit-20261214-r1','stream-twin-source-20261214-r1']
    for folder in names:
        for line in (prior.parent/folder/'sources.jsonl').read_text().splitlines():
            x=json.loads(line)
            if x.get('dataset','TwinPast')=='TwinPast':
                known.add(x['sha'])
    known.add(read(prior.parent/'stream-revision-case-20261214-r1'/'frames.json')['source']['sha'])
    # The LVBench audit stores archive hashes; compare member CRC and size separately.
    import zipfile,zlib
    archives={json.loads(x)['path'] for x in (prior.parent/names[0]/'sources.jsonl').read_text().splitlines()
              if json.loads(x).get('dataset')=='LVBench'}
    members=set()
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            members.update((x.file_size,x.CRC) for x in z.infolist())
    scans=inspect(root,'dev')
    if mode=='test':
        more=inspect(root,'test')
        assert not set(more)&set(scans)
        scans.update(more)
    flags=set()
    log=[]
    for k,r in scans.items():
        folder=Path(read(root/'design.json')['media']) if r['mode']=='dev' else root/'test_media'
        p=folder/Path(k).name
        assert sha(p)==r['video_sha']
        if r['video_sha'] in known or (p.stat().st_size,zlib.crc32(p.read_bytes())) in members:
            flags.add(k)
    for a,b in itertools.combinations(scans,2):
        u,v=scans[a],scans[b]
        sim=u['keys']@v['keys'].T
        ix=np.arange(len(sim))
        iy=sim.argmax(1)
        keep=(ix==sim.argmax(0)[iy])&(sim[ix,iy]>=.999)
        hits=int(keep.sum())
        match=bool(hits>=5 and min(np.ptp(ix[keep]),np.ptp(iy[keep]))>=10)
        same=u['scan']==v['scan'] or u['video_sha']==v['video_sha']
        exact=len(u['frames']&v['frames'])
        if same or match:
            flags.update([a,b])
        log.append(dict(a=a,b=b,hits=hits,exact=exact,match=match,same=same))
    dev={' '.join(v['text'].lower().split()) for v in read(root/'dev/queries.json')}
    repeats=[v['uid'] for v in read(root/mode/'queries.json') if mode=='test'
             and ' '.join(v['text'].lower().split()) in dev]
    return dict(exclude=sorted(flags),pairs=log,repeat_ids=repeats)


def summarize(root,mode):
    d=root/mode
    isolation=collisions(root,mode)
    prior=Path(read(root/'design.json')['prior'])
    rows=read(d/'routing.json')
    tasks={r['id']:r['task'] for r in read(prior/'raw.json') if r['video'] in read(d/'vision.json')}
    groups={}
    for r in rows:
        assert r['uid'] in tasks
        if r['video'] in isolation['exclude']:
            continue
        task=tasks[r['uid']]
        assert task in ('EPM','HLD')
        groups.setdefault(r['video'],dict(EPM=[],HLD=[]))[task].append(r)
    results={}
    for name in ['full','close15','min8','first8','first8_min8']:
        details={}
        for k,t in groups.items():
            pairs=[]
            for a,b in itertools.product(t['EPM'],t['HLD']):
                if name=='close15' and abs(float(a['cut'])-float(b['cut']))>15:
                    continue
                if 'min8' in name and min(v['decision']['n'] for v in [a,b])<8:
                    continue
                def scores(r):
                    v=r['decision']['first8' if 'first8' in name else 'full']
                    return dict(v['scores'],time=float(r['cut']))
                x,y=scores(a),scores(b)
                pairs.append(dict(epm=a['uid'],hld=b['uid'],
                    wins={arm:int(x[arm]>y[arm])+.5*int(x[arm]==y[arm]) for arm in ARMS}))
            if pairs:
                details[k]=dict(pairs=pairs,means={arm:float(np.mean([p['wins'][arm] for p in pairs])) for arm in ARMS})
        results[name]=dict(n_pairs=sum(len(v['pairs']) for v in details.values()),
                           summary=stats([v['means'] for v in details.values()]),details=details)
    profile={}
    for task in ('EPM','HLD'):
        subset=[v for g in groups.values() for v in g[task]]
        profile[task]=dict(n=len(subset),flagged=sum(v['decision']['full']['missing'] for v in subset),
            additional=sum(len(v['decision']['full']['additional']) for v in subset),
            median_time=float(np.median([float(v['cut']) for v in subset])))
    put(d/'report.json',dict(profile=profile,scans=len(groups),results=results,isolation=isolation))
    print(mode,profile,results['full']['summary'])

if __name__=='__main__':
    summarize(Path(sys.argv[1]),sys.argv[2])
