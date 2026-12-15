"""Controlled interface intervention. No new decoding on matching prompts."""
from collections import Counter
from pathlib import Path
import sys
import time

from script.run_haven_paired import paired_inputs,execute,checked,completion,Search,embedder,read,save,sha,replay_packets
from script.audit_haven_probe import replay_case


def clone_if_same(proc, lookup, peer, dest, tag, prompt, times, limit):
    import hashlib
    from script.run_stream_probe import matched_frame
    source=peer/(tag+'.input.json')
    if not source.exists():
        return None
    old=read(source)
    content=[dict(type='image') for _ in times]+[dict(type='text',text=prompt)]
    text=proc.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True)
    if old['text']!=text or old['limit']!=limit or [x[0] for x in old['frames']]!=times:
        return None
    frames=[[t,*lookup[t][1:],hashlib.sha256(matched_frame(lookup[t]).tobytes()).hexdigest()] for t in times]
    if old['frames']!=frames:
        raise ValueError('changed source frame')
    output=peer/(tag+'.output.json')
    y=read(output)
    save(dest/source.name,old)
    save(dest/output.name,dict(y,from_parent=sha(output)))
    return y['value']


def run(d):
    from script.run_haven_cpu import local_model
    parent=Path(read(d/'design.json')['parent'])
    cfg,index,tape,jobs=paired_inputs(parent)
    assert jobs==read(parent/'jobs.json')
    done=read(parent/'done.json')
    assert set(done['seals'])=={f'{a}/{u}' for u in jobs for a in ['tools','text']}
    save(d/'source.json',dict(done=sha(parent/'done.json'),design=sha(parent/'design.json')))
    _,times,refs=replay_packets(tape)
    lookup=dict(zip(times,refs,strict=True))
    search=Search(index,embedder(cfg['encoder']))
    proc,model=local_model(cfg)
    digests={}
    for uid,question in jobs.items():
        peer=parent/'tools'/uid
        hashes=checked(peer,'seal.json',done['seals']['tools/'+uid])
        assert all(sha(peer/k)==v for k,v in hashes.items())
        dest=d/uid
        dest.mkdir()
        infer=completion(proc,model,dest,lookup)
        def call(tag,prompt,frames,limit):
            if tag=='step-0':
                assert sha(dest/'initial.trace.json')==sha(peer/'initial.trace.json')
            value=clone_if_same(proc,lookup,peer,dest,tag,prompt,frames,limit)
            if value is None:
                if tag=='step-0':
                    raise ValueError('first request must match')
                return infer(tag,prompt,frames,limit)
            return value
        execute(dest,question,search,times,call,True,adapt=True)
        digests[uid]=sha(dest/'seal.json')
        print(uid,'sealed',flush=True)
    save(d/'done.json',digests)


def score(d):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(3)
    parent=Path(read(d/'design.json')['parent'])
    assert sha(parent/'done.json')==read(d/'source.json')['done']
    assert sha(parent/'design.json')==read(d/'source.json')['design']
    cfg,index,tape,jobs=paired_inputs(parent)
    done=read(d/'done.json')
    assert done.keys()==jobs.keys()
    proc=AutoProcessor.from_pretrained(cfg['model'],local_files_only=True)
    _,times,refs=replay_packets(tape)
    lookup=dict(zip(times,refs,strict=True))
    rows={}
    normalized=Counter()
    for u,q in jobs.items():
        folder=d/u
        assert sha(folder/'seal.json')==done[u]
        result,calls=replay_case(folder,q,index,times,lookup,proc,adapt=True)
        frames=[]
        reused=[]
        for tag,stats in calls.items():
            x=read(folder/(tag+'.input.json'))
            y=read(folder/(tag+'.output.json'))
            frames.extend(t[0] for t in x['frames'])
            if 'from_parent' in y:
                peer=parent/'tools'/u
                assert x==read(peer/(tag+'.input.json'))
                orig=checked(peer,tag+'.output.json',y.pop('from_parent'))
                assert y==orig
                reused.append(tag)
        assert 'step-0' in reused
        rules=[read(f).get('normalization') for f in sorted(folder.glob('step-*.trace.json'))]
        normalized.update(r for r in rules if r)
        rows[u]=dict(**result,frames=frames,normalizations=rules,reused=reused,
                     new_calls=len(calls)-len(reused),new_seconds=sum(x['seconds'] for t,x in calls.items() if t not in reused),
                     tokens=sum(x['tokens'] for x in calls.values()),final_tokens=calls['final']['tokens'],
                     final_seconds=None if 'final' in reused else calls['final']['seconds'])
    # No answer keys or intervals are opened until both arms have closed.
    seal=read(parent/'report-seal.json')
    assert seal['done.json']==sha(parent/'done.json')
    original=checked(parent,'cases.json',seal['cases.json'])
    intervals=read(Path(read(parent/'design.json')['intervals']))
    assert original.keys()==jobs.keys()
    for u,r in rows.items():
        r['correct']=r['answer']==original[u]['gold']
        r['hit']=None
        if u in intervals:
            lo,hi=intervals[u]['interval']
            r['hit']=any(lo<=t<hi for t in r['frames'])
    report=dict(n=len(rows),correct=sum(r['correct'] for r in rows.values()),
                new_calls=sum(r['new_calls'] for r in rows.values()),rules=dict(normalized),
                invalid=sum(r['stop']=='invalid request' for r in rows.values()),
                previous_invalid=sum(r['tools']['stop']=='invalid request' for r in original.values()),
                extra_action_questions=sum(r['actions']>original[u]['tools']['actions'] for u,r in rows.items()),
                visual=sum(bool(r['frames']) for r in rows.values()),hits=sum(r['hit'] is True for r in rows.values()))
    for arm in ['tools','text','M']:
        diff=[int(r['correct'])-int(original[u][arm]['correct']) for u,r in rows.items()]
        report[arm]=dict(gain=diff.count(1),loss=diff.count(-1),net=sum(diff))
    report['signal']=(report['invalid']<report['previous_invalid'] and report['extra_action_questions']>0
                      and report['tools']['net']>0)
    save(d/'cases.json',rows)
    save(d/'report.json',report)
    print(report)


if __name__=='__main__':
    {'run':run,'score':score}[sys.argv[2]](Path(sys.argv[1]))
