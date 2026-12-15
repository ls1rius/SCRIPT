"""Cost diagnostic on global visual retrieval. Annotations are used only in audit."""
import sys
from pathlib import Path
from statistics import mean

import numpy as np

from script.audit_haven_visual_scenes import load, visual_scores, guard, verify
from script.run_haven_dense_speech import frames
from script.run_haven_direct import checked, encode, leased, read, run, save, sha
from script.report_haven_direct import decision


def rank(times, scores):
    if len(times) < 50 or len(scores) != len(times) or not np.isfinite(scores).all():
        raise ValueError('incomplete visual ranking')
    order = np.argsort(-scores, kind='stable')
    return sorted(times[i] for i in order[:50]), sorted(times[i] for i in order[:16])


def prepare(d, audit=False):
    spec = read(d/'design.json')
    root = Path(spec['writer'])
    verify(root, 'writer.sha')
    cfg = read(root/'design.json')
    banks = read(root/'banks.json')
    cohort = Path(cfg['cohort'])
    qs = checked(cohort, 'cohort.json', read(cohort/'cohort_seal.json')['cohort'])
    routes = Path(spec['routes'])
    refs = checked(routes, 'routes.json', read(routes/'seal.json')['routes.json'])
    alt = Path(read(Path(cfg['access'])/'design.json')['text'])
    seal = read(alt/'seal.json')
    jobs = checked(alt, 'jobs.json', seal['jobs'])
    assert sha(alt/'text.npz') == seal['sha']
    with np.load(alt/'text.npz') as z:
        vectors = dict(zip(z['texts'].tolist(), z['features'].astype(float), strict=True))
    folder = guard(Path(cfg['baseline'])/'7b')
    plan = {}
    for k, bank in banks.items():
        times, images = load(bank)
        for u, q in qs.items():
            if q['key'] != k:
                continue
            scores = visual_scores(images, np.stack([vectors[t] for t in jobs[u]['text']]))
            selected, old = rank(times, scores)
            assert old == refs[u]['dense'] == read(folder/(u+'.json'))['M']['presentation']
            assert q['question'] == refs[u]['question'] and refs[u]['key'] == k
            path = d/(u+'.scores.json')
            candidates = dict(times=times, scores=scores.tolist())
            if audit:
                assert read(path) == candidates
            else:
                save(path, candidates)
            plan[u] = dict(key=k, question=q['question'], prompt=q['question'], times=selected,
                           control_times=old, candidates=sha(path))
    assert len(banks) == 20 and len(plan) == 276 and plan.keys() == qs.keys()
    return cfg, banks, plan


def paired(rows):
    wins = sum(r['delta'] == 1 for r in rows)
    losses = sum(r['delta'] == -1 for r in rows)
    return dict(n=len(rows), wins=wins, losses=losses, net=wins-losses)


def audit(d):
    from transformers import AutoProcessor
    status = read(d/'control/queue_status.json')
    assert status['state'] == 'complete'
    cfg, banks, plan = prepare(d, True)
    spec = read(d/'design.json')
    done = read(d/'done.json')
    assert checked(d, 'plan.json', done['plan']) == plan
    assert done['seals'].keys() == plan.keys() | {'calibration'}
    proc = AutoProcessor.from_pretrained(cfg['model'], local_files_only=True)
    history = read(Path(spec['history'])/'rows.json')
    intervals = read(Path(spec['intervals']))
    assert len(intervals) == 274 and plan.keys()-intervals.keys() == {'221','5044'}
    active = None
    rows = {}
    for tag, (ip, op) in done['seals'].items():
        control = tag == 'calibration'
        u = next(iter(plan)) if control else tag
        row = plan[u]
        key = row['key']
        if key != active:
            lookup = frames(cfg, key, banks[key])
            active = key
        x, enc = encode(proc, lookup, row, control)
        assert checked(d, tag+'.input.json', ip) == x
        y = checked(d, tag+'.output.json', op)
        assert y['tokens'] == enc.input_ids.shape[1] and y['image_tokens'] == (1344 if control else 4200)
        ref = history[u]['route']
        path = Path(ref['path'])
        assert ref['arm'] == 'M' and sha(path) == ref['sha'] and key == history[u]['key']
        old = read(path)['M']
        assert old['presentation'] == row['control_times']
        gold = 'ABCD'[history[u]['gold']]
        m, new = (decision(r['original'], gold) for r in (old, y))
        if control:
            assert y['tokens'] == old['tokens']
            calibration = dict(uid=u, same=m['answer']==new['answer'],
                max_delta=max(abs(a-b) for a,b in zip(old['original'], y['original'])))
            continue
        group = 'missing'
        if u in intervals:
            assert intervals[u]['key'] == key
            lo, hi = intervals[u]['interval']
            group = ('already' if any(lo<=t<hi for t in row['control_times']) else
                     'added' if any(lo<=t<hi for t in row['times']) else 'miss')
        rows[u] = dict(key=key, group=group, gold=gold, M=dict(m,tokens=old['tokens']),
                       wide=dict(new,tokens=y['tokens']), delta=new['correct']-m['correct'],
                       seconds=y['seconds'], prep=y['prep'])
    allrows = list(rows.values())
    report = paired(allrows)
    for arm in ('M','wide'):
        report[arm] = dict(correct=sum(r[arm]['correct'] for r in allrows),
                           tie_mean=sum(r[arm]['tie_credit'] for r in allrows),
                           tokens=mean(r[arm]['tokens'] for r in allrows))
    videos = {k:paired([r for r in allrows if r['key']==k]) for k in banks}
    report.update(groups={g:paired([r for r in allrows if r['group']==g])
                          for g in ('already','added','miss','missing')},
                  up=sum(v['net']>0 for v in videos.values()), down=sum(v['net']<0 for v in videos.values()),
                  seconds=mean(r['seconds'] for r in allrows), prep=mean(r['prep'] for r in allrows),
                  wall=done['wall'], calibration=calibration, videos=videos)
    assert report['M']['correct']==131 and report['groups']['already']['n']==122
    report['signal'] = (report['net']>=6 and report['wide']['tie_mean']>report['M']['tie_mean']
                        and report['up']>report['down'] and calibration['same'])
    save(d/'cases.json',rows)
    save(d/'report.json',report)
    save(d/'report-seal.json',{f:sha(d/f) for f in ('cases.json','report.json','done.json','freeze.sha')})
    print(report)


if __name__ == '__main__':
    d = Path(sys.argv[1])
    verify(d, 'inputs.sha')
    if sys.argv[2:] == ['read','--gpu','01']:
        cfg, banks, plan = prepare(d)
        save(d/'plan.json',plan)
        leased(d,'01',read(d/'design.json')['lease'],lambda status: run(
            d,cfg,None,plan,status,load_frames=lambda k:frames(cfg,k,banks[k]),low_memory=False))
    elif sys.argv[2:] == ['audit']:
        audit(d)
    else:
        raise ValueError('expected read --gpu 01 or audit')
