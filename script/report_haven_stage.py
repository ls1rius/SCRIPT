"""Replay and validate all offline tool calls before using the LVBench answer key."""
from collections import Counter
from pathlib import Path
from statistics import mean
import argparse
import json
import itertools
import math

from script.audit_haven_probe import replay_case, check_seal
from script.run_haven_stage import stage_spec, checked, inventory, questions, read, save, sha, verify, replay_packets


def metrics(rows):
    selected = list(rows.values())
    n = len(rows)
    correct = sum(r['correct'] for r in selected)
    diff = [int(r['correct'])-int(r['previous']) for r in selected]
    videos = Counter()
    for r,x in zip(selected,diff):
        videos[r['key']] += x
    return dict(n=n,correct=correct,previous=correct-sum(diff),accuracy=correct/n,
        tie_mean=sum(r['tie_mean'] for r in selected),gain=diff.count(1),loss=diff.count(-1),
        net=sum(diff),video_delta=dict(videos),up=sum(x>0 for x in videos.values()),
        down=sum(x<0 for x in videos.values()),stop=dict(Counter(r['stop'] for r in selected)),
        **{k:mean(r[k] for r in selected) for k in ('total_tokens','final_tokens','final_seconds',
                                                     'elapsed','calls','frames','actions')})


def audit(d,arm):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(3)
    verify(d,'stage.sha')
    spec=stage_spec(d,arm)
    sources=inventory(spec)
    jobs=questions(spec,sources)
    folder=d/arm
    assert read(folder/'control/queue_status.json')['state']=='complete'
    assert read(folder/'jobs.json')==jobs
    done=read(folder/'done.json')
    assert done['seals'].keys()==jobs.keys()
    assert {p.name for p in folder.iterdir() if p.is_dir()}==set(jobs)|{'control'}
    indexes=checked(d/'index','done.json',done['index'])
    proc=AutoProcessor.from_pretrained(spec['model'],local_files_only=True)
    speech={}
    if arm=='asr':
        assert done['speech_version']==spec['speech_version']
        path=Path(spec['speech'])
        ver=checked(path,'speech-seal.json',spec['speech_version'])
        speech=checked(path,'speech.json',ver['sha'])
        assert set(speech)==set(sources)
    reused=done.get('reused',{})
    expected={u for u,q in jobs.items() if arm=='asr' and speech[q['key']]['state']=='no audio track'}
    assert reused.keys()==expected
    rows={}
    for key,(_,digest,bank) in sources.items():
        src=d/'index'/key
        entry=indexes['streams'][key]
        assert entry['memory']==digest and sha(src/'seal.json')==entry['seal']
        check_seal(src,'seal.json')
        idx=read(src/'index.json')
        tape=Path(bank['tape'])
        assert sha(tape)==bank['tape_sha']
        _,times,refs=replay_packets(tape)
        lookup=dict(zip(times,refs,strict=True))
        for uid,q in jobs.items():
            if q['key']!=key:
                continue
            dest=folder/uid
            assert sha(dest/'seal.json')==done['seals'][uid]
            res,calls=replay_case(dest,q['question'],idx,times,lookup,proc,
                                  tools=arm!='text',speech=speech.get(key))
            if arm=='asr':
                peer=d/'visual'/uid
                if uid in reused:
                    assert reused[uid]==done['seals'][uid]==sha(peer/'seal.json')
                assert sha(dest/'initial.trace.json')==sha(peer/'initial.trace.json')
            rows[uid]=dict(key=key,reused=uid in reused,**res,total_tokens=sum(x['tokens'] for x in calls.values()),
                final_tokens=calls['final']['tokens'],final_seconds=calls['final']['seconds'],
                calls=len(calls),frames=sum(x['frames'] for x in calls.values()),
                elapsed=read(dest/'result.json')['elapsed'])
    assert rows.keys()==jobs.keys()
    return rows,done['seconds'],indexes


def stratify(rows,history,controls,split):
    """Keep the frozen paired subset and full-source generalization separate."""
    discovery,reserve=map(set,(split['discovery'],split['reserve']))
    if discovery & reserve or not controls.keys()<=rows.keys():
        raise ValueError('invalid split or missing pilot controls')
    for uid,old in controls.items():
        r=rows[uid]
        assert r['key']==old['key'] and r['key'] in discovery and r['gold']==old['gold']
        assert old['pred']['M']==history[uid]['route']['pred']
        assert all(len(old['pred'][a])==24 for a in 'MFH')
    def group(predicate):
        selected={u:r for u,r in rows.items() if predicate(u,r)}
        return metrics(selected) if selected else dict(n=0)
    by_type=sorted({t for u in rows for t in history[u]['types']})
    result=dict(clock=group(lambda u,r:history[u]['part']=='clock'),
                unclocked=group(lambda u,r:history[u]['part']!='clock'),
                reserve=group(lambda u,r:r['key'] in reserve),
                discovery=group(lambda u,r:r['key'] in discovery),
                by_type={t:group(lambda u,r:t in history[u]['types']) for t in by_type})
    result['pilot_controls']={}
    for arm in 'MFH':
        paired={u:dict(rows[u],previous=c['pred'][arm][0]==c['gold']) for u,c in controls.items()}
        result['pilot_controls'][arm]=metrics(paired)
    return result


def score(d,arm):
    rows,seconds,indexes=audit(d,arm)
    spec=stage_spec(d,arm)
    history=checked(Path(spec['history']),'rows.json',spec['history_sha'])
    for uid,r in rows.items():
        old=history[uid]
        assert old['key']==r['key']
        gold=old['gold']
        scores=r['original']
        assert all(map(math.isfinite,scores)) and len(scores)==4
        assert r['answer']=='ABCD'[scores.index(max(scores))]
        r.update(correct=r['answer']=='ABCD'[gold],gold=gold,previous=old['route']['pred'][0]==gold,
                 tie_mean=sum(max(order,key=scores.__getitem__)==gold
                              for order in itertools.permutations(range(4)))/24)
    report=metrics(rows)
    measured=[r for r in rows.values() if not r['reused']]
    report.update(reused=len(rows)-len(measured),measured=len(measured),
                  measured_final_seconds=mean(r['final_seconds'] for r in measured) if measured else None)
    split=Path(spec['split'])
    controls=Path(spec['controls'])
    groups=checked(split.parent,split.name,spec['split_sha'])
    peers=checked(controls.parent,controls.name,spec['controls_sha'])
    control_report=checked(controls.parent,'report.json',spec['controls_report'])
    assert len(peers)==control_report['n']==276
    report['strata']=stratify(rows,history,peers,groups)
    for name in 'MFH':
        assert report['strata']['pilot_controls'][name]['previous']==control_report[name]['first']
    if spec['scope']=='full':
        assert report['strata']['clock']['n']==208 and len(report['strata']['reserve']['video_delta'])==19
    writers=[Path(w['path']) for w in spec['writers']]
    report['writer_seconds']=sum(read(root/'seal.json')['seconds'] for root in writers)
    report['writer_index_bytes']=sum((root/k/'sealed.json').stat().st_size
                                     for root in writers for k in read(root/'banks.json'))
    report.update(scope=spec['scope'],arm=arm,query_seconds=seconds,index_seconds=indexes['seconds'],
                  index_bytes=sum(v['bytes'] for v in indexes['streams'].values()))
    for other in ('text','visual'):
        if other==arm or not (d/other/'score-seal.json').exists():
            continue
        peer=checked(d/other,'cases.json',read(d/other/'score-seal.json')['cases.json'])
        assert peer.keys()==rows.keys()
        paired={u:dict(r,previous=peer[u]['correct']) for u,r in rows.items()}
        report['vs_'+other]=metrics(paired)
    save(d/arm/'cases.json',rows)
    save(d/arm/'report.json',report)
    save(d/arm/'score-seal.json',{n:sha(d/arm/n) for n in ('cases.json','report.json','done.json')})
    print(json.dumps(report))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('arm',choices=['text','visual','asr'])
    args=p.parse_args()
    score(args.root,args.arm)
