"""Change only the initial memory selection. Replay raw tool decisions before scoring."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
import time

from script.audit_haven_probe import replay_case
from script.run_haven_paired import paired_inputs,execute,checked,completion,Search,embedder,read,save,sha,replay_packets
from script_core.haven_visual import VisualFirst,initial_visual


def prepare(d):
    spec=read(d/'design.json')
    parent=Path(spec['paired'])
    cfg,index,tape,jobs=paired_inputs(parent)
    assert jobs==read(parent/'jobs.json')
    route=Path(spec['candidates'])
    seal=read(route/'seal.json')
    candidates=checked(route,'routes.json',seal['routes.json'])
    times=checked(route,'times.json',seal['times.json'])
    src=Path(read(parent/'design.json')['index'])
    key=read(src/'design.json')['key']
    memory=read(Path(read(src/'design.json')['memory']))
    assert times[key]==[c['times'] for c in memory['clips']]
    assert set(jobs)=={u for u,r in candidates.items() if r['pilot']}
    initial={}
    for u,q in jobs.items():
        row=candidates[u]
        assert row['key']==key
        assert all(x['time'] in times[key][x['clip']] for x in row['ranking'])
        initial[u]=initial_visual(index,q,row['ranking'])
    _,ts,refs=replay_packets(tape)
    return cfg,index,jobs,initial,ts,dict(zip(ts,refs,strict=True))


def run(d):
    from script.run_haven_cpu import local_model
    start=time.monotonic()
    cfg,index,jobs,initial,ts,lookup=prepare(d)
    save(d/'initial.json',initial)
    search=Search(index,embedder(cfg['encoder']))
    proc,model=local_model(cfg)
    digests={}
    for u,q in jobs.items():
        print(u,time.strftime('%F %T'),flush=True)
        dest=d/u
        dest.mkdir()
        execute(dest,q,VisualFirst(search,initial[u]),ts,completion(proc,model,dest,lookup),True)
        digests[u]=sha(dest/'seal.json')
    save(d/'done.json',dict(hashes=digests,seconds=time.monotonic()-start))


def score(d):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(3)
    cfg,index,jobs,initial,ts,lookup=prepare(d)
    assert initial==read(d/'initial.json')
    proc=AutoProcessor.from_pretrained(cfg['model'],local_files_only=True)
    seals=read(d/'done.json')['hashes']
    assert jobs.keys()==seals.keys()
    rows={}
    for u,q in jobs.items():
        dest=d/u
        assert sha(dest/'seal.json')==seals[u]
        result,calls=replay_case(dest,q,index,ts,lookup,proc,visual_initial=initial[u])
        frames=[x[0] for tag,c in calls.items() if c['frames'] for x in read(dest/(tag+'.input.json'))['frames']]
        rows[u]=dict(**result,frames=frames,calls=len(calls),tokens=sum(c['tokens'] for c in calls.values()),
            final_tokens=calls['final']['tokens'],seconds=calls['final']['seconds'],
            elapsed=read(dest/'result.json')['elapsed'])
    parent=Path(read(d/'design.json')['paired'])
    original=checked(parent,'cases.json',read(parent/'report-seal.json')['cases.json'])
    intervals=read(Path(read(parent/'design.json')['intervals']))
    assert original.keys()==rows.keys()
    for u,r in rows.items():
        lo,hi=intervals[u]['interval']
        r.update(correct=r['answer']==original[u]['gold'],hit=any(lo<=t<hi for t in r['frames']))
    report=dict(n=len(rows),correct=sum(r['correct'] for r in rows.values()),
        hits=sum(r['hit'] for r in rows.values()),visual=sum(bool(r['frames']) for r in rows.values()),
        frames=mean(len(r['frames']) for r in rows.values()),stops=dict(Counter(r['stop'] for r in rows.values())),
        **{k:mean(r[k] for r in rows.values()) for k in ('tokens','final_tokens','seconds','elapsed','calls')})
    for arm in ('M','text','tools'):
        diff=[int(r['correct'])-int(original[u][arm]['correct']) for u,r in rows.items()]
        report[arm]=dict(gain=diff.count(1),loss=diff.count(-1),net=sum(diff))
    report['signal']=report['hits']>sum(r['tools']['hit'] is True for r in original.values()) and report['tools']['net']>=2
    save(d/'cases.json',rows)
    save(d/'report.json',report)
    print(report)


if __name__=='__main__':
    {'run':run,'score':score}[sys.argv[2]](Path(sys.argv[1]))
