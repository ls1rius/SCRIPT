"""Compare a typed visual planner to the original sealed first five development sources."""
from collections import Counter
from pathlib import Path
from statistics import mean
import runpy
import sys
import time

from script.audit_haven_probe import replay_case
from script.report_haven_direct import decision
from script.run_haven_interface import clone_if_same
from script.run_haven_stage import (read,save,sha,verify,checked,execute,embedder,load_model,
                                    Search,leased,replay_packets,completion)
from script_core.haven_visual import VisualFirst


def prepare(d):
    verify(d,'inputs.sha')
    spec=read(d/'design.json')
    parts=Path(spec['parts'])
    peer=parts/'visual/0'
    lib=runpy.run_path(str(parts/'parts.py'))
    cfg,base,banks,streams,keys,jobs,binding,_,_=lib['inputs'](parts,'visual',0)
    done=read(peer/'done.json')
    assert done['binding']==binding and done['seals'].keys()==jobs.keys() and len(jobs)==76
    for u,digest in done['seals'].items():
        assert lib['completed'](peer/u,digest)
    return cfg,base,banks,streams,keys,jobs,peer


def groups(inputs):
    cfg,base,banks,streams,keys,jobs,peer=inputs
    for k in keys:
        seal=checked(base/k,'seal.json',streams[k]['seal'])
        idx=checked(base/k,'index.json',seal['index.json'])
        tape=Path(banks[k]['tape'])
        assert sha(tape)==banks[k]['tape_sha']
        _,times,refs=replay_packets(tape)
        yield k,idx,times,dict(zip(times,refs,strict=True)),{u:r for u,r in jobs.items() if r['key']==k}


class FollowupSearch:
    """The control already computed the identical initial BGE search."""
    def __init__(self,index,encode):
        self.index=index
        self.overview=index['records'][index['root']]
        self.encode=encode
        self.search=None

    def find(self,*args):
        if self.search is None:
            self.search=Search(self.index,self.encode)
        return self.search.find(*args)


def run(d,inputs,status):
    cfg,_,_,_,_,jobs,peer=inputs
    start=time.monotonic()
    encode=embedder(cfg['encoder'])
    proc,model=load_model(cfg)
    seals={}
    for k,index,times,lookup,questions in groups(inputs):
        follow=FollowupSearch(index,encode)
        for u,q in questions.items():
            dest=d/u
            dest.mkdir()
            initial=read(peer/u/'initial.trace.json')
            search=VisualFirst(follow,initial)
            infer=completion(proc,model,dest,lookup)
            def call(tag,prompt,frames,limit):
                value=clone_if_same(proc,lookup,peer/u,dest,tag,prompt,frames,limit)
                if value is not None:
                    return value
                return infer(tag,prompt,frames,limit)
            execute(dest,q['question'],search,times,call,True,typed=True)
            seals[u]=sha(dest/'seal.json')
            status('reading',video=k,uid=u,completed=len(seals),planned=len(jobs))
    save(d/'done.json',dict(seals=seals,seconds=time.monotonic()-start,parent=sha(peer/'done.json')))


def score(d,inputs):
    from transformers import AutoProcessor
    cfg,_,_,_,_,jobs,peer=inputs
    assert read(d/'control/queue_status.json')['state']=='complete'
    done=read(d/'done.json')
    assert done['seals'].keys()==jobs.keys() and done['parent']==sha(peer/'done.json')
    proc=AutoProcessor.from_pretrained(cfg['model'],local_files_only=True)
    rows={}
    for k,index,times,lookup,questions in groups(inputs):
        for u,q in questions.items():
            dest=d/u
            assert sha(dest/'seal.json')==done['seals'][u]
            initial=read(peer/u/'initial.trace.json')
            result,calls=replay_case(dest,q['question'],index,times,lookup,proc,visual_initial=initial,typed=True)
            assert read(dest/'step-0-original.trace.json')['prompt'] in read(peer/u/'step-0.input.json')['text']
            reused=[]
            for tag in calls:
                output=read(dest/(tag+'.output.json'))
                if 'from_parent' in output:
                    assert read(dest/(tag+'.input.json'))==read(peer/u/(tag+'.input.json'))
                    assert checked(peer/u,tag+'.output.json',output.pop('from_parent'))==output
                    reused.append(tag)
            rows[u]=dict(key=k,**result,tokens=sum(r['tokens'] for r in calls.values()),calls=len(calls),
                frames=sum(r['frames'] for r in calls.values()),reused=reused,
                seconds=None if 'final' in reused else calls['final']['seconds'])
    side=Path(read(d/'design.json')['score'])
    controls=checked(side,'cases.json',read(side/'seal.json')['cases.json'])
    assert controls.keys()==rows.keys()
    delta=Counter()
    for u,r in rows.items():
        ref=controls[u]
        check=decision(r['original'],ref['gold'])
        assert check['answer']==r['answer'] and r['key']==ref['key']
        r.update(correct=check['correct'],tie=check['tie_credit'],gold=ref['gold'],
                 delta=int(check['correct'])-int(ref['correct']),vs_old=int(check['correct'])-int(ref['old']))
        delta[r['key']]+=r['delta']
    cases=list(rows.values())
    timed=[r['seconds'] for r in cases if r['seconds'] is not None]
    old_invalid=read(d/'invalid.json')['invalid']
    invalid=sum(r['stop']=='invalid request' for r in cases)
    report=dict(n=len(rows),correct=sum(r['correct'] for r in cases),tie=sum(r['tie'] for r in cases),
        timed=len(timed),seconds=mean(timed) if timed else None,invalid=invalid,parent_invalid=old_invalid,
        by_video=delta,visual=sum(r['frames']>0 for r in cases),stops=Counter(r['stop'] for r in cases),
        **{k:mean(r[k] for r in cases) for k in ('tokens','frames','calls')})
    for name in ('delta','vs_old'):
        report[name]=dict(wins=sum(r[name]>0 for r in cases),losses=sum(r[name]<0 for r in cases),
                          net=sum(r[name] for r in cases))
    report['signal']=(invalid*2<=old_invalid and report['delta']['net']>=3 and
        sum(x>0 for x in delta.values())>sum(x<0 for x in delta.values()) and
        report['tie']>sum(r['tie'] for r in controls.values()))
    save(d/'cases.json',rows)
    save(d/'report.json',report)
    save(d/'report-seal.json',{f:sha(d/f) for f in ('report.json','cases.json','done.json','invalid.json')})
    print(report)


if __name__=='__main__':
    d=Path(sys.argv[1])
    inputs=prepare(d)
    if sys.argv[2:]==['run','--gpu','01']:
        assert read(d/'invalid.json')['test']
        leased(d,'01',inputs[0]['lease_mib'],lambda status:run(d,inputs,status))
    elif sys.argv[2:]==['score']:
        score(d,inputs)
    else:
        raise ValueError('expected run --gpu 01 or score')
