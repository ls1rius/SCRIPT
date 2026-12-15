"""Audit image provenance, archived model inputs and paired decisions after inference."""
import argparse
import math
from pathlib import Path
from statistics import mean

from script.run_haven_direct import checked, encode, prepare, read, save, sha


def decision(scores, gold):
    assert len(scores) == 4 and all(map(math.isfinite, scores))
    best = max(scores)
    answer = 'ABCD'[scores.index(best)]
    return dict(answer=answer, correct=answer == gold,
                tie_credit=int(scores['ABCD'.index(gold)] == best) / scores.count(best))


def audit(d):
    from transformers import AutoProcessor
    assert read(d/'control/queue_status.json')['state'] == 'complete'
    done = read(d/'done.json')
    cfg, lookup, plan = prepare(d)
    assert checked(d, 'plan.json', done['plan']) == plan
    assert set(done['seals']) == set(plan) | {'calibration'} and len(plan) == 22
    parent = Path(read(d/'design.json')['parent'])
    old = checked(parent, 'cases.json', read(parent/'report-seal.json')['cases.json'])
    assert old.keys() == plan.keys()
    proc = AutoProcessor.from_pretrained(cfg['model'], local_files_only=True)
    cases = {}
    for tag, (inp, out) in done['seals'].items():
        control = tag == 'calibration'
        uid = next(iter(plan)) if control else tag
        row = plan[uid]
        data, enc = encode(proc, lookup, row, control)
        assert checked(d, tag+'.input.json', inp) == data
        y = checked(d, tag+'.output.json', out)
        assert y['tokens'] == enc.input_ids.shape[1] and y['image_tokens'] == 1344
        assert all(math.isfinite(y[k]) and y[k] > 0 for k in ('seconds', 'prep'))
        ref = read(Path(cfg['baseline'])/'7b/shards/s0'/(uid+'.json'))['M']
        assert ref['presentation'] == row['times']
        gold = old[uid]['gold']
        result = decision(y['original'], gold)
        m = decision(ref['original'], gold)
        if control:
            assert y['tokens'] == ref['tokens']
            calibration = dict(uid=uid, same_answer=m['answer']==result['answer'],
                               max_abs_delta=max(abs(a-b) for a,b in zip(ref['original'], y['original'])))
            continue
        tools = old[uid]['tools']
        t = decision(tools['original'], gold)
        for name, arm in [('M', m), ('tools', t)]:
            assert all(old[uid][name][k] == arm[k] for k in ('answer','correct'))
        cases[uid] = dict(gold=gold, M=m, tools=t, direct=result, seconds=y['seconds'],
                          final_tokens=y['tokens'], tokens=y['tokens']+tools['tokens']-tools['final_tokens'])
    rows = list(cases.values())
    report = dict(calibration=calibration, wall_with_calibration=done['wall'], n=len(rows),
                  peak_mib=max(reading.get('peak_mib',0) for reading in history(d)))
    for k in ('seconds','tokens','final_tokens'):
        report['mean_'+k] = mean(r[k] for r in rows)
    for k in ('M','tools','direct'):
        report[k] = dict(correct=sum(r[k]['correct'] for r in rows),
                         tie_mean=sum(r[k]['tie_credit'] for r in rows),
                         wins=[u for u,r in cases.items() if r['direct']['correct'] and not r[k]['correct']],
                         losses=[u for u,r in cases.items() if r[k]['correct'] and not r['direct']['correct']])
    report['signal'] = (calibration['same_answer'] and report['direct']['correct'] >= report['M']['correct']+2
                        and report['direct']['tie_mean'] > report['M']['tie_mean']
                        and report['direct']['correct'] > report['tools']['correct'])
    save(d/'cases.json', cases)
    save(d/'report.json', report)
    save(d/'report-seal.json', {k:sha(d/k) for k in ('cases.json','report.json','done.json','freeze.sha')})
    print(report)


def history(d):
    import json
    with (d/'control/history.jsonl').open() as f:
        for line in f:
            yield json.loads(line)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    audit(parser.parse_args().root)
