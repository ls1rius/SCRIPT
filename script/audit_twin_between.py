"""Native-rate continuity for sealed TwinPast endpoint pairs."""
import json
import sys
import time
from pathlib import Path
import av
import cv2
import numpy as np
from PIL import Image
from write_stream_ocr import read,save,sha


def raster(frame):
    rgb=frame.to_ndarray(format='rgb24')
    h,w=rgb.shape[:2]
    ratio=min(336/w,196/h)
    iw,ih=round(w*ratio),round(h*ratio)
    x,y=(336-iw)//2,(196-ih)//2
    canvas=np.zeros((196,336,3),dtype=np.uint8)
    canvas[y:y+ih,x:x+iw]=cv2.resize(rgb,(iw,ih),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(canvas,cv2.COLOR_RGB2YUV_I420)


def extract(d,ref):
    cv2.setNumThreads(1)
    sources={(v['group']+'_'+Path(v['path']).stem):v for v in
             map(json.loads,Path(read(d/'design.json')['sources']).read_text().splitlines())}
    plan=read(ref/'plan.json')
    rows=read(ref/'review/rows.json')
    out={}
    for key in sorted({v['key'] for v in rows}):
        src=sources[key]
        path=Path(src['path'])
        tic=time.monotonic()
        assert sha(path)==src['sha']
        pairs={}
        for i,r in enumerate(rows):
            if r['key']==key:
                a,b=[plan[key]['ordinals'][j] for j in r['indices']]
                assert a+1==b
                pairs[i]=(a,b)
        assert len(pairs)==2
        clocks=[]
        frames={}
        bounds={}
        with av.open(str(path)) as c:
            c.streams.video[0].thread_count=2
            j=0
            for n,f in enumerate(c.decode(video=0)):
                clocks.append([f.pts,str(f.time_base),f.time])
                if f.time+1e-8>=j/4:
                    bounds[j]=n
                    j+=1
                if any(a in bounds and (b not in bounds or bounds[b]==n) for a,b in pairs.values()):
                    frames[n]=raster(f)
                if all(b in bounds for _,b in pairs.values()):
                    break
        scores={}
        for i,(a,b) in pairs.items():
            lo,hi=bounds[a],bounds[b]
            data=np.stack([frames[n] for n in range(lo,hi+1)])
            for side,arr in enumerate((data[0],data[-1])):
                prev=np.asarray(Image.open(ref/'review'/f'{i}-{side}.png'))
                assert np.array_equal(prev,cv2.cvtColor(arr,cv2.COLOR_YUV2RGB_I420)),(key,i,side)
            file=d/f'{i}.npy'
            if file.exists():
                assert np.array_equal(data,np.load(file))
            else:
                with file.open('xb') as f:np.save(f,data)
            y=data[:,:196].astype(int)
            step=np.abs(np.diff(y,axis=0)).mean(axis=(1,2)).tolist()
            scores[i]=dict(lo=lo,hi=hi,sha=sha(file),step=step,endpoint=float(np.abs(y[-1]-y[0]).mean()),
                           concentration=max(step)/sum(step) if sum(step) else 0.)
        out[key]=dict(source=src,clocks=clocks,requested=sorted(frames),scores=scores,seconds=time.monotonic()-tic)
    save(d/'seal.json',out)


def score(d,ref):
    labels={i:(label,reason) for i,label,reason in (s.split('\t',2) for s in
            (ref/'review/labels.tsv').read_text().splitlines())}
    rows={i:dict(r,key=k,label=labels[i][0],reason=labels[i][1]) for k,v in read(d/'seal.json').items()
          for i,r in v['scores'].items()}
    assert rows.keys()==labels.keys() and len(rows)==24
    pos=[r for r in rows.values() if r['label']=='B']
    neg=[r for r in rows.values() if r['label'] in ('A','C')]
    def auc(k):
        return sum((p[k]>n[k])+.5*(p[k]==n[k]) for p in pos for n in neg)/(len(pos)*len(neg))
    flagged={l:[i for i,r in rows.items() if r['label']==l and r['concentration']>=.8] for l in 'ABCD'}
    ok=auc('concentration')>auc('endpoint') and 2*len(flagged['B'])>=len(pos) and not flagged['A']+flagged['C']
    result=dict(concentration=auc('concentration'),endpoint=auc('endpoint'),flagged=flagged,passed=ok)
    print(result)
    save(d/'report.json',dict(summary=result,rows=rows))


if __name__=='__main__':
    d=Path(sys.argv[1])
    ref=Path(read(d/'design.json')['reference'])
    {'extract':extract,'score':score}[sys.argv[2]](d,ref)
