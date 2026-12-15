"""Join frozen retrieval and answer reports, after closure only."""
from collections import defaultdict
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.run_stream_replay_qa import sources, guard, read, gold_labels, predict, ROOT


def audit(d):
    qa = ROOT / read(d/'design.json')['qa']
    report = read(qa/'report.json')
    assert report['complete'] and report['arms'] == ['E', 'sparse_M', 'dense_M', 'G']
    access, sparse, plans, reuse = sources(qa)
    dense_dir, sparse_dir = guard(qa/'7b'), guard(sparse/'7b')
    labels = gold_labels(ROOT / read(sparse/'design.json')['baseline'])
    hits = {r['uid']: r for r in read(access/'report.json')['rows']}
    assert len(hits) == 1089 and set(hits) <= plans.keys()
    assert [sum(r[k] for r in hits.values()) for k in 'EMG'] == [431, 549, 474]
    rows, groups, totals = {}, defaultdict(list), []
    for row in report['rows']:
        u = row['uid']
        assert u not in rows and row['key'] == plans[u]['key']
        trigger = plans[u]['trigger']
        assert trigger == row['trigger']
        pattern = 'NA'
        if u in hits:
            h = hits[u]
            assert h['key'] == row['key'] and h['trigger'] == trigger
            pattern = str(h['E']) + str(h['M'])
        x = reuse[u]['E']
        y = reuse[u]['M'] if 'M' in reuse[u] else read(sparse_dir/f'{u}.json')['M']
        z = read(dense_dir/f'{u}.json')['M']
        gold = labels[u]
        preds = np.stack([predict(v, gold) for v in (x, y, z, z if trigger else x)])
        ok = preds == gold
        np.testing.assert_allclose(ok.mean(1), row['correct'])
        totals.append(ok.mean(1))
        item = rows[u] = dict(key=row['key'], trigger=trigger, E_M_hit=pattern, tokens=z['tokens'])
        for name, i, k in [('ME', 2, 0), ('GE', 3, 0), ('MS', 2, 1)]:
            values = np.array([preds[i] != preds[k], ok[i] & ~ok[k],
                               ~ok[i] & ok[k], ~ok[i]]).mean(1)
            item[name] = values.tolist()
            groups[name, 'all'].append(values)
            if name != 'GE' or trigger:
                groups[name, pattern].append(values)
    assert len(rows) == len(plans) == 1096
    np.testing.assert_allclose(np.sum(totals, axis=0), report['totals'])
    fields = ['changed', 'gain', 'loss', 'wrong_after']
    summary = {}
    for (name, pattern), values in groups.items():
        metrics = dict(zip(fields, np.sum(values, axis=0).tolist()))
        if pattern == 'all':
            for k in ('gain', 'loss'):
                np.testing.assert_allclose(metrics[k], report['tests'][name][k])
        summary.setdefault(name, {})[pattern] = dict(n=len(values), **metrics)
    result = dict(summary=summary, fields=fields, GE_pattern_scope='triggered only',
                  mean_tokens=np.mean([v['tokens'] for v in rows.values()]), rows=rows)
    with (d/'report.json').open('x') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
