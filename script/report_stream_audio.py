"""Source-linked lexical retrieval diagnostic for previously inspected streams."""
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.stream_audio import digest, put
from script_core.stream_scene_score import mentions


def read(path):
    return json.loads(path.read_text())


def terms(text):
    return set(re.findall('[a-z0-9]{3,}',text.lower()))


def channel(query, docs):
    freq = Counter(t for doc in docs for t in doc)
    weights = {t:math.log((1+len(docs))/(1+freq[t])) for t in sorted(terms(query))}
    matches = [sorted(set(weights)&doc) for doc in docs]
    raw = [sum(weights[t] for t in row) for row in matches]
    return dict(weights=weights,matched=matches,raw=raw,scores=[v/(max(raw) or 1) for v in raw])


def route(query, visual, audio, rows):
    n = len(rows)
    assert len(visual)==len(audio)==n and n>=4
    v,a = channel(query,visual),channel(query,audio)
    scores = dict(visual=v['scores'],speech=a['scores'])
    for name,offset in [('aligned',0),('shifted',n//2)]:
        scores[name] = [v['scores'][i]+a['scores'][(i+offset)%n] for i in range(n)]
    arms = {}
    for name,values in scores.items():
        selected=sorted(range(n),key=lambda i:(-values[i],i))[:4]
        frames=[f for i in sorted(selected) for f in rows[i]['frames']]
        assert len(frames)==16
        arms[name]=dict(scores=values,selected=selected,frames=frames,stop='four windows')
    return dict(query=query,visual=v,speech=a,arms=arms)


def plan(root):
    cfg=read(root/'design.json')
    seal=read(root/'seal.json')
    vision=Path(cfg['visual'])
    prompts=read(Path(cfg['queries'])/'7b/queries.json')
    routes={}
    for key in cfg['keys']:
        path=vision/key/'sealed.json'
        assert digest(path.read_bytes())==read(vision/'seal.json')['streams'][key]
        rows=read(path)['segments']
        assert len(rows)==len(seal[key]['receipts'])
        visual,audio=[],[]
        for i,(row,h) in enumerate(zip(rows,seal[key]['receipts'])):
            path=root/key/f'{i:04}.json'
            assert digest(path.read_bytes())==h
            rec=read(path)
            src=rec['input']
            assert src['key']==key and src['index']==row['index']==i and src['begin']==i*30*44100
            assert src['source']==seal[key]['member_sha']
            assert all(i*30000<=f['ms']<src['end']*1000/44100 for f in row['frames'])
            visual.append(terms(' '.join(m['entity']+' '+m['description'] for m in mentions(key,row))))
            audio.append(terms(rec['text']))
        for uid,r in prompts['stream_'+key].items():
            if uid=='anchor':
                continue
            stem,sep,_=r['prompt'].partition('\n(A) ')
            assert sep and stem and uid not in routes
            tick=time.monotonic()
            routes[uid]=dict(key=key,**route(stem,visual,audio,rows),seconds=time.monotonic()-tick)
    put(root/'routing.json',routes)
    put(root/'routing.sha.json',dict(sha=digest((root/'routing.json').read_bytes())))


def score(root):
    assert digest((root/'routing.json').read_bytes())==read(root/'routing.sha.json')['sha']
    routes=read(root/'routing.json')
    cfg=read(root/'design.json')
    labels=read(Path(cfg['audit'])/'report.json')['cases']
    assert len(labels)==len(set(r['uid'] for r in labels))==24
    result={}
    for key in cfg['keys']:
        cases={}
        for r in labels:
            if r['key']!=key:
                continue
            uid=r['uid']
            item=routes[uid]
            assert item['key']==key
            lo,hi=r['interval']
            hits={}
            for arm,v in item['arms'].items():
                matched=[f['ms'] for f in v['frames'] if lo*1000<=f['ms']<=hi*1000]
                hits[arm]=dict(hit=bool(matched),matches=matched,n_frames=len(v['frames']),
                    overlap=any(i*30<=hi and (i+1)*30>lo for i in v['selected']))
            cases[uid]=dict(interval=[lo,hi],hits=hits)
        summary={}
        for arm in ('aligned','visual','speech','shifted'):
            def wins(a,b):
                return [uid for uid,x in cases.items() if x['hits'][a]['hit'] and not x['hits'][b]['hit']]
            summary[arm]=dict(n=len(cases),hit=sum(x['hits'][arm]['hit'] for x in cases.values()),
                overlap=sum(x['hits'][arm]['overlap'] for x in cases.values()),
                gained_by_aligned=wins('aligned',arm),lost_by_aligned=wins(arm,'aligned'))
        result[key]=dict(summary=summary,cases=cases)
        print(key,summary)
    passed=all(x['summary']['aligned']['hit']>x['summary'][arm]['hit']
               for x in result.values() for arm in ('visual','shifted'))
    put(root/'report.json',dict(passed=passed,results=result))


if __name__=='__main__':
    {'plan':plan,'score':score}[sys.argv[2]](Path(sys.argv[1]))
