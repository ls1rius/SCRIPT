"""Reconstruct every call before scoring the first sealed development group."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

from script.audit_haven_probe import replay_case
from script.run_haven_stage import checked,read,save,sha,replay_packets
from script.report_haven_direct import decision


def inspect(d):
    import runpy
    from transformers import AutoProcessor
    spec=read(d/'design.json')
    parts=Path(spec['parts'])
    helpers=runpy.run_path(str(parts/'parts.py'))
    cfg,base,banks,streams,keys,jobs,binding,_,_=helpers['inputs'](parts,'visual',0)
    root=parts/'visual/0'
    done=read(root/'done.json')
    assert done['binding']==binding and read(root/'jobs.json')==jobs
    assert len(jobs)==76 and jobs.keys()==done['seals'].keys() and not done['reused']
    assert {p.name for p in root.iterdir() if p.is_dir() and p.name.isnumeric()}==jobs.keys()
    proc=AutoProcessor.from_pretrained(cfg['model'],local_files_only=True)
    rows={}
    for k in keys:
        seals=checked(base/k,'seal.json',streams[k]['seal'])
        index=checked(base/k,'index.json',seals['index.json'])
        tape=Path(banks[k]['tape'])
        assert sha(tape)==banks[k]['tape_sha']
        _,times,refs=replay_packets(tape)
        lookup=dict(zip(times,refs,strict=True))
        for uid,q in jobs.items():
            if q['key']!=k:
                continue
            folder=root/uid
            assert helpers['completed'](folder,done['seals'][uid])
            r,calls=replay_case(folder,q['question'],index,times,lookup,proc)
            records=read(folder/'initial.trace.json')['selected']
            first=[index['records'][x['id']] for x in records]
            actions=[read(f)['event']['request']['action'] for f in folder.glob('step-*.trace.json')
                     if 'event' in read(f)]
            assert len(actions)==r['actions']
            frames=[frame[0] for tag,c in calls.items() if c['frames']
                    for frame in read(folder/(tag+'.input.json'))['frames']]
            rows[uid]=dict(key=k,**r,frames=frames,initial=[x['id'] for x in records],
               spans=[[x['first'],x['last']] for x in first],kinds=[x['kind'] for x in first],
               tools=actions,tokens=sum(c['tokens'] for c in calls.values()),calls=len(calls),
               seconds=calls['final']['seconds'],final_tokens=calls['final']['tokens'],
               elapsed=read(folder/'result.json')['elapsed'])
    assert rows.keys()==jobs.keys()
    return rows,done


def summary(rows):
    items=list(rows.values())
    delta=[int(r['correct'])-int(r['old']) for r in items]
    return dict(n=len(items),correct=sum(r['correct'] for r in items),old=sum(r['old'] for r in items),
         wins=delta.count(1),losses=delta.count(-1),net=sum(delta),
         visual=sum(bool(r['frames']) for r in items),frames=mean(len(r['frames']) for r in items),
         tie=sum(r['tie'] for r in items),old_tie=sum(r['old_tie'] for r in items),
         stops=dict(Counter(r['stop'] for r in items)),tools=dict(Counter(t for r in items for t in r['tools'])),
         kinds=dict(Counter(t for r in items for t in r['kinds'])),
         **{k:mean(r[k] for r in items) for k in ('tokens','seconds','old_tokens','final_tokens','elapsed','calls')})


def score(d):
    rows,done=inspect(d)
    spec=read(d/'design.json')
    refs=read(Path(spec['history'])/'rows.json')
    intervals=read(Path(spec['intervals']))
    for u,r in rows.items():
        ref=refs[u]
        prev=ref['route']
        assert r['key']==ref['key'] and sha(Path(prev['path']))==prev['sha']
        letter='ABCD'[ref['gold']]
        choice=decision(r['original'],letter)
        assert r['answer']==choice['answer']
        r.update(gold=letter,correct=choice['correct'],tie=choice['tie_credit'],
                 old=bool(prev['correct'][0]),old_tie=mean(prev['correct']),old_tokens=prev['tokens'],
                 clock=ref['part']=='clock',old_answer='ABCD'[prev['pred'][0]])
        if u in intervals:
            assert intervals[u]['key']==r['key']
            lo,hi=intervals[u]['interval']
            r['hit']=any(lo<=t<hi for t in r['frames'])
            r['initial_overlap']=any(a<hi and lo<=b for a,b in r['spans'])
    sub=[r for r in rows.values() if 'hit' in r]
    assert len(sub)==68 and sum(r['clock'] for r in rows.values())==7
    report=summary(rows)
    report.update(intervals=len(sub),initial_overlap=sum(r['initial_overlap'] for r in sub),
        sampled=sum(bool(r['frames']) for r in sub),hits=sum(r['hit'] for r in sub),
        correct_on_hits=sum(r['hit'] and r['correct'] for r in sub),wall=done['seconds'],
        videos={k:summary({u:r for u,r in rows.items() if r['key']==k}) for k in {x['key'] for x in rows.values()}},
        clock=summary({u:r for u,r in rows.items() if r['clock']}),
        nonclock=summary({u:r for u,r in rows.items() if not r['clock']}))
    save(d/'cases.json',rows)
    save(d/'report.json',report)
    save(d/'seal.json',{k:sha(d/k) for k in ('report.json','cases.json','freeze.sha')})
    print({k:v for k,v in report.items() if k not in ('videos','clock','nonclock')})


if __name__=='__main__':
    score(Path(sys.argv[1]))
