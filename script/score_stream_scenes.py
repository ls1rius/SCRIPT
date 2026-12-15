"""Frozen binary semantic scorer. Only sealed, question-free input records."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.gpu_queue import preferences, acquire
from script_core.stream_scene_trace import windows
from script_core.stream_scene_score import mentions, events, prompt, top_cuts


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, obj):
    with p.open('x') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)


def worker(d, cfg, data, state):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert torch.cuda.device_count()==1
    tick=time.monotonic()
    tok=AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(cfg['model'],local_files_only=True,
        torch_dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    letters=[tok.encode(x,add_special_tokens=False) for x in 'AB']
    assert all(len(a)==1 for a in letters)
    ids=[a[0] for a in letters]
    write(d/'model.json',dict(load=time.monotonic()-tick,ids=ids))
    for key,record in data.items():
        rows=record['segments']
        out=d/key
        out.mkdir()
        write(out/'mentions.json',dict(valid=[events(r) is not None for r in rows],
              mentions=[m for r in rows for m in mentions(key,r)]))
        scores={}
        trace=[]
        for lo,hi in windows(len(rows)):
            chunk=rows[lo:hi]
            assert max(r['available_after_segment'] for r in chunk)<hi
            local={}
            for base in range(1,len(chunk),2):
                batch=[(i,rev) for i in range(base,min(base+2,len(chunk))) for rev in (False,True)]
                texts=[tok.apply_chat_template([dict(role='user',content=prompt(chunk,i,rev))],
                       add_generation_prompt=True,tokenize=False) for i,rev in batch]
                encoded=tok(texts,padding=True,return_tensors='pt',add_special_tokens=False)
                f=out/f'w{lo:03}-b{base:02}'
                write(f.with_suffix('.in.json'),dict(batch=batch,texts=texts,ids=encoded.input_ids.tolist(),
                      masks=encoded.attention_mask.tolist()))
                start=time.monotonic()
                with torch.inference_mode():
                    raw=model(**encoded.to('cuda'),use_cache=False,logits_to_keep=1).logits[:,-1,ids].float().tolist()
                elapsed=time.monotonic()-start
                write(f.with_suffix('.out.json'),dict(logits=raw,seconds=elapsed))
                for (i,rev),(a,b) in zip(batch,raw,strict=True):
                    local.setdefault(lo+i,[]).append(b-a if rev else a-b)
            margins={i:sum(x)/2 for i,x in local.items()}
            old={i:scores[i] for i in margins if i in scores}
            scores.update(margins)
            trace.append(dict(span=[lo,hi],signed=local,previous=old,cuts=top_cuts(scores,hi)))
            write(out/f'w{lo:03}.json',trace[-1])
            state('scoring',key=key,processed=hi,total=len(rows))
        write(out/'sealed.json',dict(trace=trace,scores=scores,cuts=top_cuts(scores,len(rows))))
    write(d/'seal.json',dict(seconds=time.monotonic()-tick,peak_mib=torch.cuda.max_memory_allocated()/2**20,
          sha={str(p.relative_to(d)):sha(p) for k in data for p in (d/k).glob('*.json')}))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--gpu',required=True,choices=['013'])
    args=ap.parse_args()
    d=args.root
    cfg=read(d/'design.json')
    src=Path(cfg['source'])
    policy=dict(preference=list(args.gpu),minimum_free_mib=cfg['lease'],stable_observations=2)
    assert preferences(policy)==list('013')
    ctl=d/'control'
    ctl.mkdir()
    gpu=None
    def state(name,**meta):
        event=dict(state=name,at=time.time(),pid=os.getpid(),watched=preferences(policy),gpu=gpu,**meta)
        with (ctl/'history.jsonl').open('a') as f:
            print(json.dumps(event),file=f)
        write(ctl/'tmp.json',event)
        os.replace(ctl/'tmp.json',ctl/'queue_status.json')
    try:
        state('waiting_for_writer')
        while True:
            cur=read(src/'control/queue_status.json')
            if cur['state']=='complete':
                break
            if cur['state']=='failed' or not Path(f"/proc/{cur['pid']}").exists():
                raise RuntimeError('writer stopped before completion')
            time.sleep(5)
        data={}
        seal=read(src/'seal.json')
        assert list(seal['streams'])==read(src/'design.json')['keys']
        for k,h in seal['streams'].items():
            f=src/k/'sealed.json'
            assert sha(f)==h
            data[k]=read(f)
        write(d/'sources.json',seal)
        with acquire(policy,lambda info:state('waiting',admission=info)) as (gpu,_):
            assert gpu['index'] in list('013')
            os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
            state('loading')
            worker(d,cfg,data,state)
        state('complete')
    except BaseException as exc:
        state('failed',error=repr(exc))
        raise

if __name__=='__main__':
    main()
