"""Alternative as-of histories for single-citation interpretations at EOS."""
from dataclasses import asdict,replace
from pathlib import Path
import sys,time,os
import torch
from transformers import CLIPTokenizer,CLIPTextModelWithProjection
import numpy as np
from write_stream_ocr import read,save,sha
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script_core.stream_endpoint_links import EndpointHistory
from script_core.stream_revision import Observation


def encoder(cfg):
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(2)
    path=Path(cfg['clip'])
    assert sha(path/'model.safetensors')==read(Path('workdirs/online-lv-altcue-20261214-r1/seal.json'))['model']
    tok=CLIPTokenizer.from_pretrained(path,local_files_only=True)
    net=CLIPTextModelWithProjection.from_pretrained(path,local_files_only=True).eval()
    def encode(texts,path):
        t=time.monotonic()
        x=tok(texts,padding=True,truncation=True,max_length=77,return_tensors='pt')
        with torch.inference_mode():
            a=torch.cat([net(**{k:v[i:i+16] for k,v in x.items()}).text_embeds for i in range(0,len(texts),16)])
            a=torch.nn.functional.normalize(a).numpy()
        seconds=time.monotonic()-t
        if path.exists():
            with np.load(path) as z:
                assert np.array_equal(z['a'],a) and np.array_equal(z['ids'],x.input_ids.numpy())
        else:
            with path.open('xb') as f:np.savez(f,a=a,ids=x.input_ids.numpy(),mask=x.attention_mask.numpy())
        return a.astype(float),seconds
    return encode


def ledger(rows,policy,t):
    h=EndpointHistory()
    originals={}
    for i,r in enumerate(rows):
        ms=r['ms']
        name=r['mention']
        o=Observation(r['jpeg']+'#'+name,r['scene'],name,name,r['original'],ms,ms+1,t)
        originals[i]=o
        h.observe(o)
    baseline=h.snapshot(t)
    pending=[h.observe(replace(originals[i],description=r['proposal'],source=r['jpeg']+'#caption/'+str(r['id']),
                               known=t+1),replay=True) for i,r in enumerate(rows)]
    changes=[]
    for i,r in enumerate(rows):
        op=r['actions'][policy]
        if op=='append':
            changes.append(h.publish(pending[i],t+2,review='simulated-append-'+str(i),source=h.snapshot(t+1)[0][pending[i]].source))
        else:
            idx=h.decide(i,pending[i],op,t+2)
            if op=='misread':changes.append(idx)
    heads=h.current(t+2)
    assert len(heads)==len(rows)+(len(rows) if policy=='append' else 0)
    selected={}
    for i,r in enumerate(rows):
        found=sorted(v.description for v in heads.values() if v.event==r['mention'])
        ids={'append':[r['old_index'],r['new_index']],'misread':[r['new_index']],'unresolved':[r['old_index']]}[r['actions'][policy]]
        assert found==sorted(r['original'] if j==r['old_index'] else r['proposal'] for j in ids)
        selected[r['mention']]=ids
    for i in reversed(changes):h.undo(i,t+3)
    assert set(h.current(t+3).values())==set(originals.values()) and h.snapshot(t)==baseline
    assert not h.current(t-1) and not h.links(t+3)
    return dict(selected=selected,reviews=h.reviews(t+3),history=[[asdict(x) for x in seq] for seq in h.snapshot(t+3)])


def main(d):
    cfg=read(d/'design.json')
    s,q,src=map(Path,[cfg['source'],cfg['calls'],cfg['dense']])
    for root in [s,q]:
        for file,digest in read(root/'seal.json')['sha'].items():
            assert sha(root/file)==digest
    plan=read(q/'plan.json')
    scores=read(q/'scores.json')
    caps=read(q/'captions.json')
    encode=encoder(cfg)
    files={}
    for key in sorted({v['key'] for v in plan}):
        mentions=read(s/key/'mentions.json')['mentions']
        cuts=read(s/key/'sealed.json')['cuts']
        lookup={v['mention']:j for j,v in enumerate(mentions)}
        assert len(lookup)==len(mentions)
        keys=src/'gpu/shards/s0'/(key+'.npz')
        assert sha(keys)==read(src/'verified'/(key+'.json'))['input']
        with np.load(keys) as z:
            ms=z['ts'].astype(int).tolist()
            vis=z['keys'].astype(float)
            vis/=np.linalg.norm(vis,axis=1,keepdims=True)
        assert len(ms)==len(set(ms))
        ids=[i for i,v in enumerate(plan) if v['key']==key]
        assert len(ids)==24
        texts=[r['entity']+' | '+r['description'] for r in mentions]+[caps[i]['text'] for i in ids]
        path=d/(key+'.npz')
        vectors,secs=encode(texts,path)
        rows=[]
        start=time.monotonic()
        for n,i in enumerate(ids):
            item=plan[i]
            ref=item['source']
            a=lookup[ref['mention']]
            b=len(mentions)+n
            assert ref==mentions[a] and item['claim']==texts[a]
            assert ref['frames']==[item['cited']] and item['shift']==plan[ids[(n+12)%24]]['cited']
            assert sha(q/'frames'/f'{i}-cited.jpg')==item['cited']['jpeg_sha']
            sim=vis@vectors[[a,b]].T
            standard=(sim-sim.mean(0))/sim.std(0)
            assert np.isfinite(standard).all()
            old,new=[float(np.mean(scores[arm][i])) for arm in ('cited','proposal')]
            loc={}
            for name in ('cited','shift'):
                ix=ms.index(item[name]['ms'])
                u,v=standard[ix]
                loc[name]=dict(ms=ms[ix],z=[u,v],passes=bool(v>max(0,u)))
            yes=loc['cited']['passes']
            decision=dict(original=False,all=True,verified=old<=0<new,localized=yes,
                          combined=yes and new>0,shifted=loc['shift']['passes'] and new>0)
            acts={k:'misread' if v else 'unresolved' for k,v in decision.items()}
            acts['append']='append'
            rows.append(dict(id=i,mention=ref['mention'],scene=f"{key}/{max(c for c in cuts if c<=ref['clip'])}",
                             ms=item['cited']['ms'],jpeg=item['cited']['jpeg_sha'],original=texts[a],proposal=texts[b],
                             old_index=a,new_index=b,margins=[old,new],loc=loc,actions=acts))
        t=max(ms)+1000
        histories={p:ledger(rows,p,t) for p in rows[0]['actions']}
        data=dict(key=key,clock=t,rows=rows,histories=histories,texts=texts,encode_seconds=secs,
                  ledger_and_scoring_seconds=time.monotonic()-start,bank=sha(path),source=sha(s/key/'mentions.json'))
        out=d/(key+'.json')
        save(out,data)
        files[key]=sha(out)
        print(key,len(mentions),len(rows),secs)
    save(d/'seal.json',files)


if __name__=='__main__':main(Path(sys.argv[1]))
