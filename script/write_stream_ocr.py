"""Question-blind offline simulation of a closed-block streaming screen index."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import av
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script_core.stream_ocr import blocks


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def save(p,data):
    with p.open('x') as f:
        json.dump(data,f,ensure_ascii=False)


def recognize(d,j,rgb,meta,env):
    start=time.monotonic()
    stem=d/'raw'/f'{j:05}'
    image=stem.with_suffix('.png')
    if not image.exists():
        temp=stem.with_suffix('.tmp')
        with temp.open('wb') as f:
            rgb.save(f,format='PNG',compress_level=2)
        temp.rename(image)
    record=stem.with_suffix('.json')
    if record.exists():
        old=read(record)
        assert old['input']==meta and all(sha(d/'raw'/name)==h for name,h in old['hashes'].items())
        return sha(record)
    tick=time.monotonic()
    command=[str(d/'assets/usr/bin/tesseract'),str(image),'stdout','-l','eng','--psm','11','tsv']
    result=subprocess.run(command,env=env,capture_output=True,timeout=90)
    tsv=stem.with_suffix('.tsv')
    err=stem.with_suffix('.stderr')
    for path,data in ((tsv,result.stdout),(err,result.stderr)):
        if path.exists():
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:f.write(data)
    assert result.returncode==0 and result.stdout.startswith(b'level\tpage_num')
    save(record,dict(input=meta,command=command,seconds=time.monotonic()-tick,total=time.monotonic()-start,
                     hashes={p.name:sha(p) for p in (image,tsv,err)}))
    return sha(record)


def run(d):
    cfg=read(d/'design.json')
    key=cfg['key']
    src=Path(cfg['dense'])
    path=src/'gpu/shards/s0'/f'{key}.npz'
    assert sha(path)==read(src/'verified'/f'{key}.json')['input']
    with np.load(path) as z:
        ms=z['ts'].astype(int).tolist()
        plan=list(blocks(z['keys']))
    if not (d/'blocks.json').exists():
        save(d/'blocks.json',plan)
    assert read(d/'blocks.json')==plan and all(t//1000==j for j,t in enumerate(ms))
    chosen={v[k]:v['closed'] for v in plan for k in ('periodic','change')}
    print('selected',len(chosen),'blocks',len(plan),flush=True)
    row,=[v for v in map(json.loads,Path(cfg['source']).read_text().splitlines()) if v['group']==key]
    archive=Path(row['path'])
    start=time.monotonic()
    assert sha(archive)==row['sha']
    checked=time.monotonic()
    env=dict(os.environ,OMP_THREAD_LIMIT='1',OMP_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',
             LD_LIBRARY_PATH=str((d/'assets/usr/lib/x86_64-linux-gnu').resolve()),
             TESSDATA_PREFIX=str((d/'assets/usr/share/tesseract-ocr/5/tessdata').resolve()))
    (d/'raw').mkdir(exist_ok=True)
    fut=deque()
    receipts={}
    idx=0
    def collect():
        j,handle=fut.popleft()
        receipts[j]=handle.result()
        if len(receipts)%100==0:
            print(j,len(receipts),round(time.monotonic()-start,2),flush=True)
    with zipfile.ZipFile(archive) as z,z.open(row['member']) as f,av.open(f) as container,ThreadPoolExecutor(max_workers=3) as workers:
        stream=container.streams.video[0]
        assert stream.start_time==0
        stream.thread_count=3
        prev=None
        for ordinal,frame in enumerate(container.decode(stream)):
            t=frame.pts*frame.time_base
            assert prev is None or prev<t
            prev=t
            if t<idx:continue
            assert abs(t*1000-ms[idx])<=1,(idx,float(t),ms[idx])
            if idx in chosen:
                im=frame.to_image().convert('RGB')
                meta=dict(index=idx,ordinal=ordinal,pts=frame.pts,time_base=str(frame.time_base),
                          ms=ms[idx],closed=chosen[idx],rgb=hashlib.sha256(im.tobytes()).hexdigest())
                fut.append((idx,workers.submit(recognize,d,idx,im,meta,env)))
                if len(fut)>=9:collect()
            idx+=1
            if idx==len(ms):break
        while fut:collect()
    assert set(receipts)==set(chosen) and idx==len(ms)
    save(d/'seal.json',dict(source=row,decoded=ordinal+1,seconds=time.monotonic()-start,
        checked_seconds=checked-start,receipts=receipts,blocks=sha(d/'blocks.json')))
    print('sealed',len(receipts))


if __name__=='__main__':
    run(Path(sys.argv[1]))
