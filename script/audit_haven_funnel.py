"""Post-run timestamp and answer audit. Never consulted during answer inference."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import sys

from script.run_haven_direct import checked, encode
from script.run_haven_dense_speech import frames
from script.run_qwen_memory import read, save, sha, verify
from script_core.qwen_hierarchy import select_views


def trace(clips, plan, interval):
    if interval is None:
        return {'M': 'missing', 'F': 'missing', 'H': 'missing'}
    lo, hi = interval['interval']
    assert lo < hi and plan['key'] == interval['key']
    def inside(ts):
        return [t for t in ts if lo <= t < hi]
    sampled = inside([t for c in clips for t in c['times']])
    assert sampled == interval['20']
    result = {'M': 'hit' if inside(plan['M']) else 'miss'}
    for arm in 'FH':
        route = plan['routes'][arm]
        assert plan[arm] == sorted(route['initial'] + route['fill'])
        if inside(route['initial']):
            result[arm] = 'hit'
        elif inside(route['fill']):
            result[arm] = 'backfill_hit'
        elif not sampled:
            result[arm] = 'sampling'
        elif any(inside(clips[i]['times']) for i in route['order'][:4]):
            result[arm] = 'within_clip'
        else:
            result[arm] = 'ranking'
    return result


def hit(stage):
    return stage in ('hit', 'backfill_hit')


def transitions(rows, a, b):
    groups = {}
    for row in rows.values():
        s = row['stage']
        label = ('missing' if s[a] == 'missing' else
                 ('both' if hit(s[b]) else 'added') if hit(s[a]) else
                 ('lost' if hit(s[b]) else 'neither'))
        g = groups.setdefault(label, Counter(n=0, changed=0, wins=0, losses=0, net24=0))
        g['n'] += 1
        g['changed'] += row['changed'][a+b]
        delta = row['first'][a] - row['first'][b]
        g['wins'] += delta > 0
        g['losses'] += delta < 0
        g['net24'] += row['credits'][a] - row['credits'][b]
    return {k:dict(v, net=v['wins']-v['losses'], tie_net=v['net24']/24) for k,v in groups.items()}


def summary(rows):
    result = {}
    for arm in 'MFH':
        count = Counter(r['stage'][arm] for r in rows.values())
        result[arm] = dict(stages=count,
            hit=sum(hit(r['stage'][arm]) for r in rows.values()),
            hit_wrong=sum(hit(r['stage'][arm]) and not r['first'][arm] for r in rows.values()),
            correct=sum(r['first'][arm] for r in rows.values()),
            tie_mean=sum(r['credits'][arm] for r in rows.values())/24)
        if arm != 'M':
            result[arm]['ranking_largest'] = count['ranking'] > max(count['within_clip'],count['sampling'])
    for pair in ('HM','FM','HF'):
        result[pair] = transitions(rows, *pair)
    return result


def audit(d):
    from transformers import AutoProcessor
    spec = read(d/'design.json')
    root = Path(spec['root'])
    verify(root, 'writer.sha')
    cfg = read(root/'design.json')
    plans = checked(root,'plan.json',read(root/'prepared.json')['plan'])
    banks = read(root/'banks.json')
    sources = read(root/'seal.json')['streams']
    cases = read(root/'cases.json')
    report = read(root/'report.json')
    intervals = read(Path(spec['intervals']))
    history = read(Path(spec['history'])/'rows.json')
    assert len(plans) == len(cases) == 276 and cases.keys() == plans.keys()
    assert len(intervals) == 274 and plans.keys()-intervals.keys() == {'221','5044'}
    assert len(banks) == len(sources) == 20 and banks.keys() == sources.keys()
    assert read(root/'qa/control/queue_status.json')['state'] == 'complete'
    hashes = read(root/'qa/done.json')['hashes']
    raw = root/'qa/raw'
    proc = AutoProcessor.from_pretrained(cfg['model'], local_files_only=True)
    rows = {}
    seen = set()
    active = None
    for i,(u,p) in enumerate(plans.items()):
        k = p['key']
        if active != k:
            lookup = frames(cfg,k,banks[k])
            clips = checked(root/k,'sealed.json',sources[k])['clips']
            active = k
        c, h = cases[u], history[u]
        assert k == c['key'] == h['key'] and c['gold'] == h['gold']
        assert p['source'] == sources[k] and p['reference'] == h['route']['sha']
        assert c['pred']['M'] == h['route']['pred']
        for arm in 'FH':
            assert select_views(clips,p['ranks'][arm],dict(p['candidates'])) == p['routes'][arm]
        old = Path(h['route']['path'])
        m = checked(old.parent,old.name,p['reference'])['M']
        assert p['M'] == m['presentation'] and c['tokens'] == m['tokens']
        credits, first = {}, {}
        for arm in 'MFH':
            src = next(a for a in 'MFH' if p[a] == p[arm])
            assert c['sources'][arm] == src
            if src != arm:
                assert c['pred'][arm] == c['pred'][src]
            elif arm != 'M' or i == 0:
                name = u+'-'+arm
                seen.add(name)
                x, enc = encode(proc,lookup,dict(question=p['question'],times=p[arm]),True)
                x['images'] = x.pop('hashes')
                assert x == checked(raw,name+'.input.json',hashes[name]['input'])
                y = checked(raw,name+'.output.json',hashes[name]['output'])
                assert y['tokens'] == enc.input_ids.shape[1] == c['tokens'] and y['image_tokens'] == 1344
                if arm == 'M':
                    assert y['original'] == m['original']
                else:
                    assert c['measured'][arm] == y['seconds'] > 0
                scores = y['original']
                assert c['pred'][arm] == [max(order,key=scores.__getitem__) for order in permutations(range(4))]
            credits[arm] = c['pred'][arm].count(c['gold'])
            first[arm] = c['pred'][arm][0] == c['gold']
        rows[u] = dict(key=k,stage=trace(clips,p,intervals.get(u)),credits=credits,first=first,
                       changed={a+b:p[a]!=p[b] for a,b in ('HM','FM','HF')})
    assert seen == hashes.keys()
    result = summary(rows)
    assert result['M']['hit'] == 122 and result['M']['correct'] == 131
    for a in 'MFH':
        assert result[a]['correct'] == report[a]['first'] and result[a]['tie_mean'] == report[a]['correct']
    for a,b in ('HM','FM','HF'):
        groups = result[a+b].values()
        assert sum(v['n'] for v in groups) == 276
        assert sum(v['net24'] for v in groups)/24 == report[a+b]['net']
        assert sum(v['net'] for v in groups) == report[a]['first']-report[b]['first']
    result['verified_calls'] = len(seen)
    save(d/'cases.json',rows)
    save(d/'report.json',result)
    save(d/'seal.json', {str(p):sha(p) for p in (d/'cases.json',d/'report.json',d/'freeze.sha',
        root/'cases.json',root/'report.json',root/'plan.json',root/'qa/done.json',root/'seal.json')})
    print(result)


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
