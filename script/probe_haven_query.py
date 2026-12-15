"""CPU integration test for one archived video. Never load the answer key."""
import hashlib
import json
from pathlib import Path
import sys
import time
from script.run_qwen_memory import read, save, sha
from script.run_qwen_comparison import embedder, replay_packets, matched_frame
from script_core.haven_query import Search, run_query, sample


def completion(proc, model, dest, lookup):
    import torch
    def call(tag, prompt, times, limit):
        images = [matched_frame(lookup[t]) for t in times]
        content = [dict(type='image') for _ in images]+[dict(type='text',text=prompt)]
        text = proc.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
        enc = proc(text=[text],images=images or None,return_tensors='pt')
        refs = [[t,*lookup[t][1:],hashlib.sha256(im.tobytes()).hexdigest()] for t,im in zip(times,images)]
        size = enc.input_ids.shape[1]
        save(dest/(tag+'.input.json'),dict(text=text,ids=enc.input_ids.tolist(),frames=refs,limit=limit,tokens=size))
        enc = enc.to(model.device)
        start = time.monotonic()
        with torch.inference_mode():
            if limit:
                ids = model.generate(**enc,do_sample=False,max_new_tokens=limit)[0,size:].tolist()
                value = proc.tokenizer.decode(ids,skip_special_tokens=True)
            else:
                ids = [proc.tokenizer.encode(x,add_special_tokens=False) for x in 'ABCD']
                assert all(len(x)==1 for x in ids)
                logits = model(**enc,logits_to_keep=1).logits[0,-1].float()
                value = logits[[x[0] for x in ids]].tolist()
        save(dest/(tag+'.output.json'),dict(ids=ids,value=value,seconds=time.monotonic()-start))
        print(tag,value,flush=True)
        return value
    return call


def probe(d):
    from script.run_haven_cpu import local_model
    spec = read(d/'design.json')
    root = Path(spec['run'])
    cfg = read(root/'design.json')
    for name,digest in read(d/'index-seal.json').items():
        assert sha(d/name)==digest
    assert sha(Path(spec['memory']))==read(d/'source.json')['source']
    key = spec['key']
    tape = Path(cfg['baseline'])/'7b/banks'/('stream_'+key)
    assert sha(tape)==read(root/'banks.json')[key]['tape_sha']
    _,times,refs = replay_packets(tape)
    cohort = Path(cfg['cohort'])
    assert sha(cohort/'cohort.json')==read(cohort/'cohort_seal.json')['cohort']
    uid,q = next((u,r) for u,r in read(cohort/'cohort.json').items() if r['key']==key)
    dest = d/uid
    dest.mkdir()
    start = time.monotonic()
    search = Search(read(d/'index.json'),embedder(cfg['encoder']))
    proc,model = local_model(cfg)
    call = completion(proc,model,dest,dict(zip(times,refs,strict=True)))
    def log(tag, data):
        save(dest/(tag+'.trace.json'),data)
    ready = time.monotonic()
    result = run_query(q['question'],search,times,call,log)
    result.update(prepare=ready-start,elapsed=time.monotonic()-ready)
    save(dest/'result.json',result)
    if not list(dest.glob('*-vision.input.json')):
        # Separate integration check. Never feed its result to the scored decision.
        frames = sample(times,0,4,True)
        call('diagnostic-vision','Describe visible text and people, preserving uncertainty.',frames,96)
    save(dest/'seal.json',{p.name:sha(p) for p in dest.glob('*.json')})


if __name__=='__main__':
    probe(Path(sys.argv[1]))
