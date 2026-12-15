"""Build a blind visual index before opening any question, then seal all routes."""
from pathlib import Path
from fractions import Fraction
import hashlib
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script_core.stream_support import route


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def put(p,data):
    with p.open('x') as f:
        json.dump(data,f,indent=2,ensure_ascii=False)


def read(p):
    return json.loads(p.read_text())


def frames(path):
    import av
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        stream.thread_count=2
        prev=None
        target=0
        for ordinal,frame in enumerate(container.decode(stream)):
            if frame.pts is None:
                raise ValueError('missing PTS')
            raw=frame.pts*frame.time_base
            if prev is None:
                first=raw
            if prev is not None and raw<=prev:
                raise ValueError('nonmonotone PTS')
            prev=raw
            t=raw-first
            if t>=target:
                if t>=target+1:
                    raise ValueError('clock gap')
                im=frame.to_image().convert('RGB')
                yield im,dict(t=str(t),pts=frame.pts,base=str(frame.time_base),ordinal=ordinal,
                              rgb_sha=hashlib.sha256(im.tobytes()).hexdigest(),size=im.size)
                target+=1


def write_scan(d,path,record,processor,model,torch):
    assert sha(path)==record['video_sha']
    start=time.monotonic()
    meta=[]
    batches=[]
    buf=[]
    def emit():
        n=len(buf)
        # Pad final batch without loading any extra samples from another stream.
        data=processor(images=buf+[buf[-1]]*(8-n),return_tensors='pt')
        with torch.inference_mode():
            keys=model(**data).image_embeds[:n]
            batches.append(torch.nn.functional.normalize(keys).numpy())
        buf.clear()
    for im,r in frames(path):
        meta.append(r)
        buf.append(im)
        if len(buf)==8:
            emit()
    if buf:
        emit()
    matrix=np.concatenate(batches)
    assert len(matrix)==len(meta) and np.isfinite(matrix).all()
    np.testing.assert_allclose(np.linalg.norm(matrix,axis=1),1,atol=1e-5)
    dest=d/(path.stem+'.npy')
    with dest.open('xb') as f:
        np.save(f,matrix)
    put(d/(path.stem+'.json'),dict(frames=meta,video_sha=record['video_sha'],sha=sha(dest),
        seconds=time.monotonic()-start,bytes=dest.stat().st_size,source_bytes=path.stat().st_size))
    print(path.name,len(meta),round(time.monotonic()-start,2),flush=True)


def query_inputs(cfg,sources,mode):
    prior=Path(cfg['prior'])
    raw=prior/'raw.json'
    assert sha(raw)=='dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97'
    blind=read(prior/'blind.json')
    out=[]
    for r in read(raw):
        if r['video'] not in sources or 'realtime' not in r or r['realtime']<=0:
            continue
        assert (blind[r['video']]['bucket']==0)==(mode=='dev')
        assert [r['id'],r['realtime']] in blind[r['video']]['queries']
        out.append(dict(video=r['video'],uid=r['id'],cut=str(r['realtime']),text=r['question']))
    assert len(out)==len({r['uid'] for r in out})==sum(len(blind[k]['queries']) for k in sources)
    return out


def run(root,mode):
    assert mode in ('dev','test') and os.environ['CUDA_VISIBLE_DEVICES']==''
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    from transformers import CLIPTokenizer, CLIPTextModelWithProjection
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    cfg=read(root/'design.json')
    src=Path(cfg['media'])
    manifest=read(src/'manifest.json') if mode=='dev' else read(root/'test_media/manifest.json')
    base=src if mode=='dev' else root/'test_media'
    sources={name:r for name,r in manifest.items() if 'local' in r}
    assert len(sources)==(4 if mode=='dev' else 26)
    d=root/mode
    d.mkdir(exist_ok=True)
    vision=CLIPVisionModelWithProjection.from_pretrained(cfg['clip'],local_files_only=True).eval()
    proc=CLIPImageProcessor.from_pretrained(cfg['clip'],local_files_only=True)
    for k,r in sorted(sources.items()):
        p=base/r['local']
        assert p.name==Path(k).name
        f=d/(p.stem+'.json')
        if f.exists():
            assert read(f)['video_sha']==sha(p)==r['video_sha'] and read(f)['sha']==sha(f.with_suffix('.npy'))
            continue
        write_scan(d,p,r,proc,vision,torch)
    del vision
    sealed={k:sha(d/(Path(k).stem+'.json')) for k in sources}
    if not (d/'vision.json').exists():
        put(d/'vision.json',sealed)
    assert read(d/'vision.json')==sealed
    queries=query_inputs(cfg,sources,mode)
    if not (d/'queries.json').exists():
        put(d/'queries.json',queries)
    assert read(d/'queries.json')==queries
    tok=CLIPTokenizer.from_pretrained(cfg['clip'],local_files_only=True)
    text=CLIPTextModelWithProjection.from_pretrained(cfg['clip'],local_files_only=True).eval()
    records=[]
    for r in queries:
        p=d/(Path(r['video']).stem+'.json')
        frames_meta=read(p)['frames']
        times=[Fraction(x['t']) for x in frames_meta]
        assert Fraction(r['cut'])<=len(times), (r['uid'],r['cut'],len(times))
        query=tok(r['text'],return_tensors='pt',truncation=False)
        assert query.input_ids.shape[1]<=77
        start=time.monotonic()
        with torch.inference_mode():
            vec=text(**query).text_embeds[0].numpy()
        feats=np.load(p.with_suffix('.npy'),mmap_mode='r')
        decision=route(times,feats,vec,Fraction(r['cut']))
        n=decision['n']
        assert route(times[:n],feats[:n],vec,Fraction(r['cut']))==decision
        records.append(dict(uid=r['uid'],video=r['video'],cut=r['cut'],tokens=query.input_ids.tolist(),
            text_key=vec.tolist(),decision=decision,seconds=time.monotonic()-start))
    put(d/'routing.json',records)
    put(d/'seal.json',{p.name:sha(p) for p in d.glob('*.json')})
    print(mode,len(sources),len(records),'sealed')

if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
