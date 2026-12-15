"""Extend the sealed pilot ASR after material verification. No question access."""
import argparse
import math
from pathlib import Path
import time

from script.run_qwen_memory import read,save,sha,leased
from script.freeze_haven_stage import snapshot
from script.run_haven_paired import checked

RATE=16000
WINDOW=RATE*15


def bounds(record):
    """Return PCM bounds and offset on the video clock, accurate to one sample."""
    if record['state']=='no audio track':
        if any(s['codec_type']=='audio' for s in record['streams']):
            raise ValueError('audio mislabeled as absent')
        return None
    if record['state']!='decoded' or abs(record['duration_error'])>=.15:
        raise ValueError('unverified stream duration')
    video=next(s for s in record['streams'] if s['codec_type']=='video')
    offset=round(record['audio_minus_video']*RATE)
    lo=max(0,-offset)
    video_end=math.floor(float(video["duration"])*RATE)-offset
    # Retain normal codec padding as in the pilot, but clip long trailing audio.
    end=record["samples"] if record["samples"]-video_end < RATE*.15 else video_end
    if end<=lo:
        raise ValueError('audio and video clocks do not overlap')
    return lo,end,offset


def materials(spec):
    prior=Path(spec['prior'])
    src=Path(spec['audio'])
    bank=checked(Path(spec['materials']),'banks.json',spec['banks_sha'])
    pilot=checked(prior,'speech.json',spec['pilot_sha'])
    clips=checked(src,'seal.json',spec['source_seal'])
    assert len(pilot)==20 and len(clips)==83 and set(clips)==set(bank)-set(pilot)
    assert sha(prior/'model/model.safetensors')==spec['model_sha']
    meta={}
    for key,digest in clips.items():
        rec=checked(src/'audio',key+'.json',digest)
        assert rec['key']==key and rec['tape_sha']==bank[key]['tape_sha']
        if bounds(rec) is not None:
            pcm=src/'audio'/(key+'.pcm')
            assert sha(pcm)==rec['pcm'] and pcm.stat().st_size==2*rec['samples']
        meta[key]=rec
    return pilot,meta


def freeze(out,prior,audio,mats):
    spec=dict(prior=str(prior),audio=str(audio),materials=str(mats),
              hypothesis='Recover an uncertain, speaker-unknown transcript on every available audio track. Compare later to visual-only with the same sources.',
              gate='103 source keys exactly, including silent tracks. Require verified PCM, aligned half-open intervals, token decoding and hashes before evaluation. No labels or questions.',
              source_seal=sha(audio/'seal.json'),banks_sha=read(mats/'seal.json')['banks.json'],
              pilot_sha=read(prior/'speech-seal.json')['sha'],model_sha=read(prior/'design.json')['weight_sha'])
    materials(spec)
    out.mkdir()
    save(out/'design.json',spec)
    snapshot(out,'asr.sha',Path(__file__).resolve().parents[1] if Path(__file__).resolve().parents[1].name=='runtime' else None)


def write(out,spec,meta,status):
    import torch
    import numpy as np
    from transformers import WhisperForConditionalGeneration,WhisperFeatureExtractor,WhisperTokenizerFast
    start=time.monotonic()
    path=Path(spec['prior'])/'model'
    net=WhisperForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.float16).eval().cuda()
    tok=WhisperTokenizerFast.from_pretrained(path,local_files_only=True)
    fe=WhisperFeatureExtractor.from_pretrained(path,local_files_only=True)
    hashes={}
    for key,r in meta.items():
        span=bounds(r)
        if span is None:
            continue
        lo,end,offset=span
        (out/key).mkdir()
        data=np.memmap(Path(spec['audio'])/'audio'/(key+'.pcm'),dtype='<i2',mode='r')
        chunks=range(lo,end,WINDOW)
        for i in range(0,len(chunks),16):
            batch=chunks[i:i+16]
            waves=[data[j:min(end,j+WINDOW)].astype(np.float32)/32768 for j in batch]
            features=fe(waves,sampling_rate=RATE,return_attention_mask=True,return_tensors='pt')
            with torch.inference_mode():
                ids=net.generate(input_features=features.input_features.cuda().half(),
                    attention_mask=features.attention_mask.cuda(),do_sample=False,num_beams=1,max_new_tokens=128).tolist()
            for j,v in zip(batch,ids,strict=True):
                name=f'{key}/{(j-lo)//WINDOW}.json'
                save(out/name,dict(start=(j+offset)/RATE,end=(min(j+WINDOW,end)+offset)/RATE,
                                  ids=v,text=tok.decode(v,skip_special_tokens=True)))
                hashes[name]=sha(out/name)
            status('transcribing',key=key,completed=i+len(batch),planned=len(chunks),total=len(hashes))
    save(out/'done.json',dict(hashes=hashes,seconds=time.monotonic()-start))


def audit(out,spec,streams,meta):
    from transformers import WhisperTokenizerFast
    assert read(out/'control/queue_status.json')['state']=='complete'
    hashes=read(out/'done.json')['hashes']
    tok=WhisperTokenizerFast.from_pretrained(Path(spec['prior'])/'model',local_files_only=True)
    names=set()
    for key,r in meta.items():
        span=bounds(r)
        if span is None:
            streams[key]=dict(key=key,state='no audio track',chunks=[])
            continue
        lo,end,offset=span
        rows=[]
        for i,j in enumerate(range(lo,end,WINDOW)):
            name=f'{key}/{i}.json'
            names.add(name)
            c=checked(out,name,hashes[name])
            assert c['start']==(j+offset)/RATE and c['end']==(min(j+WINDOW,end)+offset)/RATE
            assert c['ids'] and tok.decode(c['ids'],skip_special_tokens=True)==c['text']
            rows.append(dict(start=c['start'],end=c['end'],speaker=None,text=c['text'],
                             source=str(out/name),sha=hashes[name]))
        streams[key]=dict(key=key,state='transcribed',member=r['movie_sha'],pcm=r['pcm'],
                          start=(lo+offset)/RATE,chunks=rows)
    assert names==set(hashes)=={str(p.relative_to(out)) for k in meta for p in (out/k).glob('*.json')}
    assert len(streams)==103
    save(out/'speech.json',streams)
    save(out/'speech-seal.json',dict(sha=sha(out/'speech.json'),
         videos={k:dict(state=v['state'],chunks=len(v['chunks'])) for k,v in streams.items()}))


if __name__=='__main__':
    from script.run_qwen_memory import verify
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('stage',choices=['freeze','write','audit'])
    p.add_argument('--inputs',type=Path,nargs=3,metavar=('PRIOR','AUDIO','MATERIALS'))
    p.add_argument('--gpu',choices=['01'])
    args=p.parse_args()
    if args.stage=='freeze':
        if not args.inputs:
            p.error('expected --inputs PRIOR AUDIO MATERIALS')
        freeze(args.root,*args.inputs)
    else:
        verify(args.root,'asr.sha')
        cfg=read(args.root/'design.json')
        original,meta=materials(cfg)
        if args.stage=='write':
            if args.gpu!='01':
                p.error('pass --gpu 01')
            leased(args.root,args.gpu,4096,lambda status:write(args.root,cfg,meta,status))
        else:
            audit(args.root,cfg,original,meta)
