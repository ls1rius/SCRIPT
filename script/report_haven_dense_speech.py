"""Closed-run audit of the 20-video development AV comparison."""
import math
import json
from pathlib import Path
from statistics import mean
import sys

from script.report_haven_direct import decision, history
from script.run_haven_dense_speech import (inputs, checked, read, save, sha, frames,
    encode, augment, SpeechSearch, embedder)


def summary(rows):
    assert rows
    deltas = [int(r['av']['correct'])-int(r['M']['correct']) for r in rows]
    times = [r['seconds'] for r in rows if r['seconds'] is not None]
    return dict(n=len(rows), wins=deltas.count(1), losses=deltas.count(-1), net=sum(deltas),
                timed=len(times), seconds=mean(times) if times else None,
                **{arm:dict(correct=sum(r[arm]['correct'] for r in rows),
                            tie_mean=sum(r[arm]['tie_credit'] for r in rows),
                            tokens=mean(r[arm]['tokens'] for r in rows)) for arm in ('av','M')})


def check_plan(archived, job, dialogue):
    reconstructed = augment(job, dialogue)
    if archived != json.loads(json.dumps(reconstructed, allow_nan=False)):
        raise ValueError('retrieval plan changed')


def audit(d, out=None):
    out = d if out is None else out
    from transformers import AutoProcessor
    assert read(d/'control/queue_status.json')['state']=='complete'
    cfg,banks,speech,jobs = inputs(d)
    spec = read(d/'design.json')
    done = read(d/'done.json')
    costs = checked(d,'retrieval.json',done['retrieval'])
    plan = checked(d,'plan.json',costs['plan'])
    assert jobs.keys()==plan.keys()==costs['query'].keys()
    assert banks.keys()==costs['index'].keys()
    assert set(done['seals'])==set(jobs)|{'calibration'}
    proc = AutoProcessor.from_pretrained(cfg['model'],local_files_only=True)
    encoder = embedder(cfg['encoder'])
    active = None
    results = {}
    for i,(u,r) in enumerate(plan.items()):
        key = jobs[u]['key']
        if active != key:
            lookup = frames(cfg,key,banks[key])
            search = SpeechSearch(encoder,speech=speech[key],video=key)
            active = key
        dialogue = search.dialogue(jobs[u]['question']) if search.speech is not None else None
        check_plan(r,jobs[u],dialogue)
        for control in ([True,False] if i==0 else [False]):
            tag = 'calibration' if control else u
            seal = done['seals'][tag]
            if dialogue is None and not control:
                assert seal==dict(reused=r['source'])
                continue
            x,enc = encode(proc,lookup,r,control)
            assert checked(d,tag+'.input.json',seal['input'])==x
            y = checked(d,tag+'.output.json',seal['output'])
            assert y['tokens']==enc.input_ids.shape[1] and y['image_tokens']==1344
            assert all(math.isfinite(y[k]) and y[k]>0 for k in ('seconds','prep'))
            results[tag]=y
    assert {f.stem.split('.')[0] for f in d.glob('*.output.json')}==set(results)
    refs = read(Path(spec['history'])/'rows.json')
    rows = {}
    for u,r in plan.items():
        ref = refs[u]
        path = Path(ref['route']['path'])
        assert ref['key']==r['key'] and ref['route']['sha']==r['source']==sha(path)
        m = read(path)['M']
        assert m['presentation']==r['times'] and ref['route']['arm']=='M'
        gold = 'ABCD'[ref['gold']]
        old = decision(m['original'],gold)
        assert old['correct']==ref['route']['correct'][0]
        if u==next(iter(plan)):
            cal = results['calibration']
            assert cal['tokens']==m['tokens']
            calibration = dict(uid=u,same=decision(cal['original'],gold)==old,
                max_delta=max(abs(a-b) for a,b in zip(cal['original'],m['original'],strict=True)))
        y = results.get(u,m)
        rows[u] = dict(key=r['key'],gold=gold,M=dict(old,tokens=m['tokens']),
            av=dict(decision(y['original'],gold),tokens=y['tokens']),
            seconds=y['seconds'] if u in results else None,transcribed=r['dialogue'] is not None)
    videos = {k:summary([r for r in rows.values() if r['key']==k]) for k in banks}
    report = summary(list(rows.values()))
    assert report['M']['correct']==131 and report['timed']==260
    prior = {'JTa_Ue2MSwc','f8DKD78BrQA'}
    up = sum(v['net']>0 for v in videos.values())
    down = sum(v['net']<0 for v in videos.values())
    report.update(up=up,down=down,calibration=calibration,wall=done['wall'],
        peak_mib=max(r.get('peak_mib',0) for r in history(d)),
        index_seconds=sum(costs['index'].values()),load_seconds=costs['load'],
        mean_query_seconds=mean(costs['query'].values()),
        speech_bytes=(Path(spec['speech'])/'speech.json').stat().st_size,
        prior=summary([r for r in rows.values() if r['key'] in prior]),
        other_audio=summary([r for r in rows.values() if r['key'] not in prior and r['transcribed']]),
        signal=calibration['same'] and report['net']>=6 and up>down and
               report['av']['tie_mean']>report['M']['tie_mean'])
    assert report['prior']['n']==38
    for name,data in [('cases',rows),('videos',videos),('report',report)]:
        save(out/(name+'.json'),data)
    seal={name:sha(out/name) for name in ('cases.json','videos.json','report.json')}
    seal.update({name:sha(d/name) for name in ('done.json','seal.sha','audit.sha')})
    if out != d:
        seal.update(revision=sha(out/'audit.py'),design=sha(out/'design.json'))
    save(out/'report-seal.json',seal)
    print(report)


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
