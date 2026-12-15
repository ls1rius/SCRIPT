"""Spatial audit of early exits. A supported image transform is not object identity."""
from execute_twin_early import (clip, features, relation, save, sha, read, cv2, np, time,
                                Path, Fraction, sys)


def geometry(p, q, width=336, height=196):
    cv2.setRNGSeed(1214)
    m, mask = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=3.)
    good = np.flatnonzero(mask) if m is not None else np.array([],dtype=int)
    cells = [sorted({int(x*3/width)+3*int(y*3/height) for x,y in pts[good]}) for pts in (p,q)]
    return dict(transform=m.tolist() if m is not None else None,
                inliers=good.tolist(), cells=cells, support=len(good)>=6 and min(map(len,cells))>=3)


def inspect(d, key, j, pair, x, net):
    rec=dict(key=key,peak=j,old=x['final'],final=x['final'],direct=x['final'],
             check_s=0,extra_s=0,action=x['action'],interval=x['interval'])
    if x['action']!='local':
        return rec
    tic=time.monotonic()
    a,b=[features(im,net) for im in pair]
    assert list(map(list,relation(a,b)['pairs']))==x['links']['pairs']
    i,k=np.array(x['links']['pairs']).T
    p,q=a[1][i],b[1][k]
    start=time.monotonic()
    result=geometry(p,q)
    rec.update(check_s=time.monotonic()-start,recompute_s=start-tic,
               first=p.tolist(),last=q.tolist(),geometry=result)
    if result['support']:
        return rec
    left,right=map(Fraction,x['interval'])
    path=Path(x['source']['path'])
    assert sha(path)==x['source']['sha']
    tic=time.monotonic()
    pts,seq=clip(path,left,right,right)
    for im,f in zip(pair,(seq[0],seq[-1])):
        assert np.array_equal(im,cv2.cvtColor(f,cv2.COLOR_YUV2RGB_I420))
    steps=np.abs(np.diff(seq[:,:196].astype(int),axis=0)).mean(axis=(1,2)).tolist()
    c=max(steps)/sum(steps) if sum(steps) else 0.
    elapsed=time.monotonic()-tic
    file=d/f'{key}-{j}.npy'
    with file.open('xb') as f:
        np.save(f,seq)
    return dict(rec,action='verify',direct='B',final='B' if c>=.6 else 'same',
                extra_s=elapsed,pts=pts,steps=steps,concentration=c,sha=sha(file))


def choose(a,b):
    return 'Y' if a=='same' and b=='B' else 'X'


def run(d):
    cfg=read(d/'design.json')
    prior=Path(cfg['prior'])
    orig=read(prior/'routes.json')
    plan=read(Path(cfg['plan']))
    src=Path(cfg['source'])
    cv2.setNumThreads(1)
    net=cv2.SIFT_create(nfeatures=512)
    out={}
    for key,v in plan.items():
        path=src/'7b/frames'/(key+'.npy')
        assert sha(path)==v['sha']==orig[key]['sha']
        arr=np.load(path)
        rows=[]
        receipts=[]
        for j,indices in enumerate(v['links']):
            name=f'{key}-{j}.json'
            prev=prior/name
            assert sha(prev)==orig[key]['receipts'][j]
            rec=inspect(d,key,j,arr[indices],read(prev),net)
            rec['prior']=str(prev)
            save(d/name,rec)
            receipts.append(sha(d/name))
            rows.append(rec)
        a,b=rows
        acts=dict(linked=choose(a['final'],b['final']),first=choose(a['old'],b['old']),
                  local=choose(a['direct'],b['direct']),strong='X',weak='Y')
        assert acts['first']==orig[key]['actions']['linked']
        old=orig[key]['cost']['linked']
        check=old+sum(r['check_s'] for r in rows)
        costs=dict(first=old,linked=check+sum(r['extra_s'] for r in rows),local=check,strong=0,weak=0)
        out[key]=dict(actions=acts,sha=v['sha'],cost=costs,receipts=receipts)
    save(d/'routes.json',out)
    save(d/'seal.json',dict(sha=sha(d/'routes.json'),parents=sorted({k[:-2] for k in plan})))


if __name__=='__main__':
    run(Path(sys.argv[1]))
