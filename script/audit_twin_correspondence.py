"""Query-blind support across retained TwinPast images. No identity claims."""
import hashlib
import sys
import time
from pathlib import Path
import cv2
import numpy as np
from write_stream_ocr import read,save,sha


def neighbors(a,b):
    if len(b)<2 or not len(a):
        return []
    return [[m.queryIdx,m.trainIdx,m.distance,n.trainIdx,n.distance]
            for m,n in cv2.BFMatcher().knnMatch(a,b,k=2)]


def relation(a,b):
    g,x,u=a
    h,y,v=b
    forward=neighbors(u,v)
    backward=neighbors(v,u)
    rev={(j,i) for i,j,d,_,e in backward if d<.75*e}
    pairs=[(i,j) for i,j,d,_,e in forward if d<.75*e and (i,j) in rev]
    cells=[sorted({int(pt[m[z],0]*3/g.shape[1])+3*int(pt[m[z],1]*3/g.shape[0])
                  for m in pairs}) for z,pt in enumerate((x,y))]
    return dict(forward=forward,backward=backward,pairs=pairs,cells=cells,
                support=len(pairs)>=6 and min(map(len,cells))>=3,
                distinct=-len(pairs),endpoint=float(cv2.absdiff(g,h).mean()))


def choose(links):
    return 'Y' if links[0]['support'] and not links[1]['support'] else 'X'


def route(d):
    cv2.setNumThreads(1)
    sift=cv2.SIFT_create(nfeatures=512)
    src=Path(read(d/'design.json')['source'])
    plan=read(d/'plan.json')
    parents=sorted({k[:-2] for k in plan},key=lambda k:hashlib.sha256(('review-rel-1214/'+k).encode()).hexdigest())
    assert len(parents)==142
    out={}
    (d/'features').mkdir()
    for k in parents[42:]:
        for side in 'AB':
            key=k+'_'+side
            r=plan[key]
            path=src/'7b/frames'/(key+'.npy')
            assert sha(path)==r['sha']
            imgs=np.load(path)
            assert imgs.shape==(4,196,336,3)
            features=[]
            raw={}
            tic=time.monotonic()
            for n,im in enumerate(imgs):
                g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
                kp,desc=sift.detectAndCompute(g,None)
                if desc is None:
                    desc=np.empty((0,128),dtype=np.float32)
                points=np.asarray([(*f.pt,f.size,f.angle,f.response,f.octave) for f in kp]).reshape(-1,6)
                raw[f'p{n}']=points
                raw[f'd{n}']=desc
                features.append((g,points,desc))
            feature_time=time.monotonic()-tic
            data={}
            for name in ('linked','crossed'):
                tic=time.monotonic()
                links=[(a,r['links'][i^(name=='crossed')][1]) for i,(a,_) in enumerate(r['links'])]
                values=[relation(features[a],features[b]) for a,b in links]
                data[name]=dict(links=links,values=values,seconds=time.monotonic()-tic)
            dest=d/'features'/f'{key}.npz'
            np.savez(dest,**raw)
            acts={a:choose(row['values']) for a,row in data.items()}
            acts.update(inverted=choose(data['linked']['values'][::-1]),strong='X',weak='Y',base='DL')
            out[key]=dict(features=sha(dest),source=r['sha'],feature_time=feature_time,actions=acts,**data)
    save(d/'routes.json',out)
    save(d/'seal.json',dict(sha=sha(d/'routes.json'),parents=parents,opencv=cv2.__version__))


def review(d,routes):
    rows=read(d/'review/rows.json')
    labels=(d/'review/labels.tsv').read_text().splitlines()
    assert len(labels)==len(rows)==40 and len({r['key'] for r in rows})==20
    results=[]
    for i,r in enumerate(rows):
        num,l,reason=labels[i].split('\t')
        assert int(num)==i and l in ('A','B','C','D')
        v=routes[r['key']]['linked']
        assert v['links'][r['peak']]==r['indices']
        x=v['values'][r['peak']]
        results.append(dict(**r,label=l,reason=reason,**{k:x[k] for k in ('support','distinct','endpoint','cells')}))
    p=[i for i,r in enumerate(results) if r['label']=='B']
    n=[i for i,r in enumerate(results) if r['label'] in ('A','C')]
    def kernel(k):
        x=np.array([v[k] for v in results])
        return .5+.5*np.sign(x[p,None]-x[n])
    a,b=kernel('distinct'),kernel('endpoint')
    assert all(rows[i]['key']==rows[i+1]['key'] for i in range(0,40,2))
    w=np.random.default_rng(1214).multinomial(20,[.05]*20,10000).repeat(2,axis=1)
    size=w[:,p].sum(1)*w[:,n].sum(1)
    z=((w[:,p]@(a-b))*w[:,n]).sum(1)[size>0]/size[size>0]
    counts={l:[i for i,r in enumerate(results) if r['label']==l and r['support']] for l in 'ABCD'}
    ok=min(len(p),len(n))>=5 and a.mean()>b.mean() and len(counts['B'])<=1 and 2*sum(results[i]['support'] for i in n)>=len(n)
    summary=dict(positive=len(p),negative=len(n),support=counts,local=a.mean(),endpoint=b.mean(),
                 ci=np.quantile(z,[.025,.975]).tolist(),valid=len(z),passed=bool(ok))
    print(summary)
    save(d/'review.json',dict(summary=summary,rows=results))


if __name__=='__main__':
    d=Path(sys.argv[1])
    if sys.argv[2]=='route':
        route(d)
    elif sys.argv[2]=='review':
        assert sha(d/'routes.json')==read(d/'seal.json')['sha']
        review(d,read(d/'routes.json'))
