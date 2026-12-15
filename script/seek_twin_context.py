"""Execute only triggered source seeks. Exclude full file hash audit from replay timing."""
from pathlib import Path
import sys,json,time
import av,cv2
import numpy as np
from PIL import Image
from audit_twin_between import raster
from audit_twin_correspondence import relation
from write_stream_ocr import sha,read,save


def features(rgb,net):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    pts,desc=net.detectAndCompute(gray,None)
    return gray,np.asarray([v.pt for v in pts]).reshape(-1,2),desc if desc is not None else np.empty((0,128),np.float32)


def execute(d):
    cv2.setNumThreads(1)
    dest=d/'seek'
    dest.mkdir(exist_ok=True)
    sources={r['group']+'_'+Path(r['path']).stem:r for r in
             map(json.loads,Path(read(d/'design.json')['sources']).read_text().splitlines())}
    plan=read(d/'plan.json')
    rows=read(d/'review/rows.json')
    gate=read(d/'gate.json')
    out={}
    net=cv2.SIFT_create(nfeatures=512)
    for i,v in enumerate(rows):
        action=gate[str(i)]
        k=v['key']
        if not action['trigger']:
            out[i]=dict(action='skip',final=action['first'],decoded=0,seconds=0)
            continue
        meta=dest/f'{i}.json'
        bank=dest/f'{i}.npy'
        if meta.exists():
            old=read(meta)
            assert old['sha']==sha(bank) and old['key']==k
            out[i]=old
            continue
        src=sources[k]
        path=Path(src['path'])
        start=time.monotonic()
        assert sha(path)==src['sha']
        a,b=[plan[k]['ordinals'][j] for j in v['indices']]
        assert b==a+1
        tic=time.monotonic()
        raw=[]
        pts=[]
        with av.open(str(path)) as c:
            st=c.streams.video[0]
            st.thread_count=1
            assert st.start_time==0
            c.seek(int(a/4/st.time_base),stream=st,backward=True,any_frame=False)
            for f in c.decode(video=0):
                pts.append([f.pts,str(f.time_base),f.time])
                if f.time+1e-8<a/4:continue
                raw.append(raster(f))
                if f.time+1e-8>=b/4:break
        assert len(raw)>1 and pts[-1][-1]+1e-8>=b/4
        decoded=time.monotonic()
        rgb=[cv2.cvtColor(r,cv2.COLOR_YUV2RGB_I420) for r in (raw[0],raw[-1])]
        diff=np.abs(np.diff(np.array(raw)[:,:196].astype(int),axis=0)).mean(axis=(1,2)).tolist()
        concentration=max(diff)/sum(diff) if sum(diff) else 0.
        links=relation(*(features(im,net) for im in rgb))
        final='B' if not links['support'] and concentration>=.60 else 'same'
        end=time.monotonic()
        for j,im in enumerate(rgb):
            assert np.array_equal(im,np.asarray(Image.open(d/'review'/f'{i}-{j}.png'))),(k,i,j)
        if bank.exists():
            assert np.array_equal(np.load(bank),raw)
        else:
            with bank.open('xb') as f:np.save(f,raw)
        out[i]=dict(key=k,source=src,action='inspect',ordinals=[a,b],pts=pts,
                    decoded=len(pts),frames=len(raw),seconds=end-tic,decoding=decoded-tic,validation=tic-start,
                    concentration=concentration,links=links,final=final,sha=sha(bank))
        save(meta,out[i])
    save(dest/'executed.json',out)


def verify(d):
    out=read(d/'seek/executed.json')
    pred=read(d/'pred.json')
    assert len(out)==len(pred)==60
    for i,v in enumerate(pred):
        r=out[str(i)]
        assert (r['action']=='inspect')==v['trigger'] and r['final']==v['pred']['adaptive']
        if v['trigger']:
            assert r['concentration']==v['concentration'] and r['links']['support']==v['support']
            assert sha(d/'seek'/f'{i}.npy')==sha(d/f'{i}.npy')
    stats={k:sum(r.get(k,0) for r in out.values()) for k in ('decoded','frames','seconds','decoding','validation')}
    print(stats)
    save(d/'seek/verified.json',stats)


if __name__=='__main__':{'execute':execute,'verify':verify}[sys.argv[2]](Path(sys.argv[1]))
