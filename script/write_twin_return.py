"""Question-blind scene return candidates on closed archived prefixes."""
from pathlib import Path
import time,sys,hashlib,itertools
import av,cv2
import numpy as np
from PIL import Image
from write_stream_ocr import read,save,sha


def summarize(frame):
    rgb=frame.to_ndarray(format='rgb24')
    h,w=rgb.shape[:2]
    scale=min(336/w,196/h)
    iw,ih=round(w*scale),round(h*scale)
    x,y=(336-iw)//2,(196-ih)//2
    canvas=np.zeros((196,336,3),dtype=np.uint8)
    canvas[y:y+ih,x:x+iw]=cv2.resize(rgb,(iw,ih),interpolation=cv2.INTER_AREA)
    return np.asarray(Image.fromarray(canvas).resize((56,32),Image.Resampling.BOX)),hashlib.sha256(canvas.tobytes()).hexdigest()


def write(d,key,r):
    receipt=d/f'{key}.json'
    bank=d/f'{key}.npy'
    if receipt.exists():
        old=read(receipt)
        assert old['source']==r and old['sha']==sha(bank)
        return sha(receipt)
    path=Path(r['src']['path'])
    assert sha(path)==r['src']['sha']
    tic=time.monotonic()
    frames=[]
    trace=[]
    count=0
    with av.open(str(path)) as c:
        video=c.streams.video[0]
        video.thread_count=1
        for f in c.decode(video=0):
            if f.time>=r['end']-1e-8:break
            assert f.time_base*f.pts*24==count
            count+=1
            if f.time_base*f.pts*4<len(frames):continue
            im,digest=summarize(f)
            frames.append(im)
            trace.append([f.pts,str(f.time_base),f.time,digest])
    elapsed=time.monotonic()-tic
    assert len(trace)>=6 and trace[-1][2]<r['end']
    if bank.exists():
        assert np.array_equal(np.load(bank),frames)
    else:
        with bank.open('xb') as f:np.save(f,frames)
    save(receipt,dict(source=r,decoded=count,trace=trace,seconds=elapsed,sha=sha(bank)))
    return sha(receipt)


def route(bank):
    x=bank.astype(np.int16)
    n=len(x)
    delta=np.abs(np.diff(x,axis=0)).mean(axis=(1,2,3))
    peaks=sorted(set((1+np.argsort(-delta,kind='stable')[:16]).tolist()+[1,n-1]))
    def dist(i,j):
        return float(np.abs(x[i]-x[j]).mean())
    candidates=[]
    for a,b in itertools.combinations(peaks,2):
        if b-a<4:continue
        strength=float(min(delta[a-1],delta[b-1]))
        outside,inside=dist(a-1,b),dist(a,b-1)
        wrong=(dist(a-1,b-1)+dist(a,b))/2
        scores=dict(both=strength-(outside+inside)/2,jump=strength,
                    outer_only=strength-outside,inner_only=strength-inside,cross=strength-wrong)
        candidates.append(dict(a=a,b=b,outside=outside,inside=inside,wrong=wrong,scores=scores))
    winners={k:max(range(len(candidates)),key=lambda i:candidates[i]['scores'][k])
             for k in candidates[0]['scores']}
    choices={k:[candidates[i]['a'],candidates[i]['b']-1] for k,i in winners.items()}
    a,b=choices['both']
    choices.update(outer=[a-1,b+1],first=[0,1],uniform=[n//3,2*n//3])
    return dict(delta=delta.tolist(),peaks=peaks,candidates=candidates,winners=winners,choices=choices)


if __name__=='__main__':
    cv2.setNumThreads(1)
    d=Path(sys.argv[1])
    sealed={}
    for key,r in read(d/'manifest.json').items():
        receipt=write(d,key,r)
        file=d/f'{key}.route.json'
        if not file.exists():
            tic=time.monotonic()
            data=route(np.load(d/f'{key}.npy'))
            save(file,dict(receipt=receipt,seconds=time.monotonic()-tic,**data))
        assert read(file)['receipt']==receipt
        sealed[key]=sha(file)
        print(key,len(sealed),flush=True)
    assert len(sealed)==184
    save(d/'seal.json',sealed)
