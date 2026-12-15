"""Temporal event anchor readouts, without reading labels or task outcomes."""
import os
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_stream_replay_qa import read,write,reader,prepare,ROOT
from script_core.stream_event_anchor import clause,choose,ARMS


def embeddings(d,model,texts,expected):
    import torch
    from transformers import CLIPTokenizer, CLIPTextModelWithProjection
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(4)
    start=time.monotonic()
    assert reader.sha(model/'model.safetensors')==expected
    net=CLIPTextModelWithProjection.from_pretrained(model,local_files_only=True).eval()
    tok=CLIPTokenizer.from_pretrained(model,local_files_only=True)
    cache={}
    for off in range(0,len(texts),32):
        batch=texts[off:off+32]
        x=tok(batch,padding=True,return_tensors='pt')
        assert x.input_ids.shape[1]<=77
        write(d/f'encoder-{off}.json',dict(text=batch,ids=x.input_ids.tolist(),mask=x.attention_mask.tolist()))
        with torch.inference_mode():
            vals=torch.nn.functional.normalize(net(**x).text_embeds.float()).numpy()
        cache.update(zip(batch,vals))
    with (d/'anchor.npz').open('xb') as f:
        np.savez(f,text=texts,vec=np.stack([cache[k] for k in texts]))
    return cache,time.monotonic()-start


def plan(d):
    start=time.monotonic()
    base=ROOT/read(d/'design.json')['base']
    old=base/'7b'
    reader.clean.verify(old)
    prev=read(base/'design.json')
    access=ROOT/prev['access']
    assert reader.sha(access/'access.json')==prev['sha']
    cfg=read(access/'design.json')
    prior=read(access/'access.json')
    dense=ROOT/cfg['continuous']
    alt=ROOT/cfg['text']
    spec=read(alt/'seal.json')
    assert reader.sha(alt/'jobs.json')==spec['jobs'] and reader.sha(alt/'text.npz')==spec['sha']
    jobs=read(alt/'jobs.json')
    prompts=read(old/'queries.json')
    assert len(jobs)==1096 and set(jobs)==set(prior)
    clauses={u:clause(r['text'][0]) for u,r in jobs.items()}
    write(d/'clauses.json',clauses)
    accepted={u:v for u,v in clauses.items() if 'reject' not in v}
    texts=sorted({v['anchor'] for v in accepted.values()})
    print('accepted',len(accepted),'unique clauses',len(texts),flush=True)
    vec,secs=embeddings(d,Path(read(dense/'gpu/protocol.json')['clip']),texts,spec['model'])
    with np.load(alt/'text.npz') as z:
        enc=dict(zip(z['texts'].tolist(),z['features'].astype(float)))
    rows={}
    scores=d/'scores'
    scores.mkdir()
    submitted={}
    banks={}
    ref=read(old/'reference.json')
    for bank,questions in prompts.items():
        us=[u for u in questions if u in accepted]
        if 'anchor' in questions:
            submitted[bank]={'anchor':questions['anchor']}
        if not us and 'anchor' not in questions:
            continue
        banks[bank]=old/'banks'/bank
        if not us:
            continue
        key=bank.removeprefix('stream_')
        feat=dense/'gpu/shards/s0'/f'{key}.npz'
        assert reader.sha(feat)==read(dense/'verified'/f'{key}.json')['input']
        with np.load(feat) as z:
            features=z['keys'].astype(float)
            ms=z['ts'].astype(np.int64)
        features/=np.linalg.norm(features,axis=1,keepdims=True)
        vals={}
        for u in us:
            tick=time.monotonic()
            req=questions[u]
            assert key==jobs[u]['key']==prior[u]['key']
            assert req['prompt'].split('\n(A) ')[0].strip()==jobs[u]['text'][0]
            vectors=np.stack([enc[t] for t in jobs[u]['text']]+[vec[accepted[u]['anchor']]])
            sims=features@vectors.T
            sims/=np.linalg.norm(vectors,axis=1)
            z=(sims-sims.mean(axis=0))/sims.std(axis=0).clip(1e-9)
            m=z[:,0]+.5*z[:,1:5].max(axis=1)
            seq=np.argsort(-m,kind='stable')[:16].tolist()
            assert seq==prior[u]['M'],u
            vals[u]=np.column_stack((m,sims))
            trials={arm:choose(ms,m,sims[:,0 if arm=='whole' else 5],accepted[u]['marker'],arm) for arm in ARMS}
            elapsed=time.monotonic()-tick
            views={}
            aliases={}
            assert req['views']['M']==(ms[sorted(seq)]/1000).tolist()
            for arm,r in trials.items():
                times=(ms[r['selected']]/1000).tolist()
                assert len(set(times))==16 and times==sorted(times)
                alias='M' if times==req['views']['M'] else next((a for a,v in views.items() if v==times),arm)
                if alias==arm:
                    views[arm]=times
                aliases[arm]=alias
            if views:
                submitted.setdefault(bank,{})[u]=dict(prompt=req['prompt'],views=views)
            rows[u]=dict(key=key,old=sorted(seq),trials=trials,aliases=aliases,seconds=elapsed)
        with (scores/f'{key}.npz').open('xb') as f:
            np.savez(f,ms=ms,**vals)
    assert set(rows)==set(accepted)
    write(d/'routes.json',rows)
    prepare(d,submitted,banks,ref)
    count=sum(len(r['views']) for q in submitted.values() for u,r in q.items() if u!='anchor')
    write(d/'seal.json',dict(n=len(rows),videos=len(list(scores.glob('*.npz'))),views=count,
        encoder_seconds=secs,seconds=time.monotonic()-start,
        columns=['M','stem','choice1','choice2','choice3','choice4','anchor'],
        sha={str(p.relative_to(d)):reader.sha(p) for p in [*scores.glob('*.npz'),*d.glob('encoder-*.json'),
            d/'design.json',d/'routes.json',d/'anchor.npz',d/'clauses.json',d/'7b/frozen_hashes.json']}))
    print('sealed',len(rows),count)


if __name__=='__main__':
    plan(Path(sys.argv[1]))
