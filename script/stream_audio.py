"""Append-only ASR candidates from disjoint, closed PCM windows."""
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path

import av
import numpy as np
from scipy.signal import resample_poly


def digest(b):
    return hashlib.sha256(b).hexdigest()


def put(path, data):
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False)


def windows(container, clock):
    stream = container.streams.audio[0]
    video = container.streams.video[0]
    assert video.start_time == 0 and clock['video']['pts'][0] == 0
    rate = stream.rate
    assert rate == 44100
    limit = int(video.duration * video.time_base * rate)
    assert abs(limit/rate - clock['video']['duration']) < .001
    buf = np.empty(30*rate, dtype=np.float32)
    pos = used = 0
    for frame in container.decode(audio=0):
        assert frame.pts * frame.time_base * rate == pos and frame.sample_rate == rate
        assert frame.format.name == 'fltp'
        x = frame.to_ndarray().mean(axis=0)
        assert len(x) == frame.samples
        off = 0
        while off < len(x) and pos < limit:
            take = min(limit-pos, len(buf)-used, len(x)-off)
            buf[used:used+take] = x[off:off+take]
            pos, off, used = pos+take, off+take, used+take
            if used == len(buf) or pos == limit:
                yield pos-used, pos, resample_poly(buf[:used], 160, 441)
                used = 0
        if pos == limit:
            break
    assert pos == limit and used == 0


def main(root):
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    torch.set_num_threads(4)
    cfg = json.loads((root/'design.json').read_text())
    rows = [json.loads(line) for line in Path(cfg['sources']).read_text().splitlines()]
    model = WhisperForConditionalGeneration.from_pretrained(root/'model',local_files_only=True).eval()
    processor = WhisperProcessor.from_pretrained(root/'model',local_files_only=True)
    summary = {}
    for key in cfg['keys']:
        row, = [v for v in rows if v['group']==key]
        dest = root/key
        dest.mkdir(exist_ok=True)
        start = time.monotonic()
        receipts = []
        with open(row['path'],'rb') as archive:
            assert hashlib.file_digest(archive,'sha256').hexdigest() == row['sha']
        with zipfile.ZipFile(row['path']) as z:
            with z.open(row['member']) as f:
                member_sha = hashlib.file_digest(f,'sha256').hexdigest()
            with z.open(row['member']) as f, av.open(f) as container:
                for i,(lo,hi,x) in enumerate(windows(container,row['clocks'])):
                    path = dest/f'{i:04}.json'
                    pcm = path.with_suffix('.npy')
                    meta = dict(key=key,source=member_sha,index=i,rate=44100,begin=lo,end=hi,
                                samples=len(x),sha=digest(x.tobytes()),rms=float(np.sqrt(np.mean(x*x))))
                    if pcm.exists():
                        assert np.array_equal(np.load(pcm),x)
                    else:
                        with pcm.open('xb') as target:
                            np.save(target,x)
                    if path.exists():
                        assert json.loads(path.read_text())['input']==meta
                    else:
                        tick = time.monotonic()
                        inputs = processor(x,sampling_rate=16000,return_tensors='pt',return_attention_mask=True)
                        with torch.inference_mode():
                            tokens = model.generate(**inputs,task='transcribe',do_sample=False,
                                                    num_beams=1,max_new_tokens=384)[0].tolist()
                        put(path,dict(input=meta,tokens=tokens,raw=processor.decode(tokens),
                            text=processor.decode(tokens,skip_special_tokens=True),
                            seconds=time.monotonic()-tick,status='unverified'))
                    receipts.append(digest(path.read_bytes()))
                    if i%10==0:
                        print(key,i,round(time.monotonic()-start,2),flush=True)
        summary[key]=dict(source=row,member_sha=member_sha,receipts=receipts,seconds=time.monotonic()-start)
    put(root/'seal.json',summary)


if __name__=='__main__':
    main(Path(sys.argv[1]))
