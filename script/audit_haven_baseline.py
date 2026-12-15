"""Compare sealed HAVEN-style runs to both direct readers without model calls."""
import argparse
from collections import Counter
from itertools import permutations
import math
from pathlib import Path
from statistics import mean

from script.run_qwen_memory import read, save, sha


def verified(folder, seal):
    hashes = read(folder / seal)
    for key, digest in hashes.items():
        path = Path(key) if key.startswith("workdirs/") else folder / key
        if sha(path) != digest:
            raise ValueError(f'archive changed: {key}')
    return hashes


def outcomes(scores, gold):
    if len(scores) != 4 or not all(map(math.isfinite, scores)) or gold not in range(4):
        raise ValueError('invalid scores or label')
    return [max(order, key=scores.__getitem__) == gold for order in permutations(range(4))]


def compare(rows, arm, control):
    votes = [0] * 24
    videos = Counter()
    wins = losses = 0
    for row in rows:
        a, b = row[arm], row[control]
        if len(a) != 24 or len(b) != 24:
            raise ValueError('missing priority')
        for j, (x, y) in enumerate(zip(a, b)):
            votes[j] += x-y
        wins += a[0] and not b[0]
        losses += b[0] and not a[0]
        videos[row['key']] += a[0]-b[0]
    assert votes[0] == wins-losses == sum(videos.values())
    return dict(wins=wins, losses=losses, net=votes[0], priority_net=votes,
                mean_net=mean(votes), up=sum(x>0 for x in videos.values()),
                down=sum(x<0 for x in videos.values()), video_delta=videos)


def summarize(rows, arms):
    result = dict(n=len(rows), videos=len({r['key'] for r in rows}))
    for arm in ['M', 'wide']+arms:
        correct = sum(r[arm][0] for r in rows)
        result[arm] = dict(correct=correct, accuracy=correct/len(rows),
                           tie_mean=sum(sum(r[arm]) for r in rows)/24)
    for arm in arms:
        for peer in (['M','wide','visual'] if arm=='asr' else ['M','wide']):
            result[arm+'_vs_'+peer] = compare(rows, arm, peer)
    return result


def load_pilot(folder):
    verified(folder, 'seal.json')
    rows = {}
    for i in (0,1):
        path = folder/f'group{i}.json'
        assert sha(path) == read(folder/f'group{i}-seal.json')['sha']
        sub = read(path)
        assert not rows.keys() & sub.keys()
        rows.update(sub)
    assert len(rows)==312
    return rows


def audit(d, stage):
    spec = read(d/'design.json')
    direct, membership, pilot, root, bridge = (Path(spec[k]) for k in
        ('direct','membership','pilot','full','bridge'))
    verified(direct, 'full-seal.json')
    verified(membership, 'seal.json')
    controls = read(direct/'full-cases.json')
    plan = read(membership/'cases.json')
    history = read(Path(spec['history'])/'rows.json')
    assert len(plan)==1549 and plan.keys()==controls.keys()==history.keys()
    pilot_cases = load_pilot(pilot)
    assert set(pilot_cases)=={u for u,r in plan.items() if r['group']<2}
    partial = stage=='pilot'
    arms = ['visual','asr'] if stage=='paired' else ['visual']
    expected = set(pilot_cases if partial else plan)
    inputs = [d/'freeze.sha',direct/'full-seal.json',membership/'seal.json',pilot/'seal.json']
    data, reports = {}, {}
    if partial:
        data['visual'] = pilot_cases
    else:
        replay = read(bridge/'replay.json')
        assert replay['protocol']==sha(bridge/'freeze.sha')
        assert replay['done']==sha(bridge/'visual/2/done.json')
        assert set(replay['cases'])=={'4158','4160'}
        inputs.append(bridge/'replay.json')
        for arm in arms:
            folder = root/arm
            verified(folder,'score-seal.json')
            inputs.append(folder/'score-seal.json')
            data[arm] = read(folder/'cases.json')
            reports[arm] = read(folder/'report.json')
            done = read(folder/'done.json')
            assert data[arm].keys()==done['seals'].keys()==expected
            assert len(done['parts'])==6 and reports[arm]['n']==1549
            for u,r in replay['cases'].items():
                assert done['seals'][u]==r['seal']
            if arm=='asr':
                assert set(done['reused'])=={u for u in expected if plan[u]['reuse']}
                assert len(done['reused'])==175
                verified(Path(spec['tracks']),'seal.json')
                inputs.append(Path(spec['tracks'])/'seal.json')
    rows = {}
    for u in sorted(expected):
        h, meta, control = history[u], plan[u], controls[u]
        assert h['key']==meta['key']==control['key']
        assert control['reserve']==meta['reserve']
        assert control['M']==[v==h['gold'] for v in h['route']['pred']]
        if meta['clock']:
            assert control['M']==control['wide']
        row = dict(meta,M=control['M'],wide=control['wide'])
        for arm in arms:
            case = data[arm][u]
            scores = case['original']
            assert case['key']==h['key']
            assert case['answer']=='ABCD'[scores.index(max(scores))]
            assert case['gold']==('ABCD'[h['gold']] if partial else h['gold'])
            row[arm] = outcomes(scores,h['gold'])
            assert row[arm][0]==case['correct']
            if u in pilot_cases and arm=='visual':
                assert scores==pilot_cases[u]['original']
            if arm=='asr':
                assert case['reused']==meta['reuse']
                if meta['reuse']:
                    assert scores==data['visual'][u]['original']
        rows[u] = row
    result = dict(stage=stage,all=summarize(list(rows.values()),arms))
    for name,field,value in [('reserve','reserve',True),('clock','clock',True),
                             ('transcribed','reuse',False),('silent','reuse',True)]:
        subset = [r for r in rows.values() if r[field]==value]
        if subset:
            result[name]=summarize(subset,arms)
    total=result['all']
    if partial:
        ref=read(pilot/'report.json')['all']
        assert total['visual']['correct']==ref['correct'] and total['visual_vs_M']['net']==ref['net']
    else:
        assert total['videos']==103 and total['M']['correct']==730 and total['wide']['correct']==761
        assert [result[k]['n'] for k in ('reserve','clock','transcribed','silent')]==[268,208,1374,175]
        for arm in arms:
            ref=reports[arm]
            assert total[arm]['correct']==ref['correct'] and math.isclose(total[arm]['tie_mean'],ref['tie_mean'])
            assert total[arm+'_vs_M']['net']==ref['net']
            total[arm]['shortfall']=max(0,852-ref['correct'])
        if 'asr' in arms:
            assert total['asr_vs_visual']['net']==result['transcribed']['asr_vs_visual']['net']
            assert total['asr_vs_visual']['net']==reports['asr']['vs_visual']['net']
    out=d/stage
    out.mkdir()
    save(out/'report.json', result)
    save(out/'cases.json', rows)
    save(out/'seal.json',{str(f):sha(f) for f in inputs+[out/'report.json',out/'cases.json']})
    print(stage,total['n'],{k:total[k]['correct'] for k in ['M','wide']+arms})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=['pilot','visual','paired'])
    args=parser.parse_args()
    audit(args.root,args.stage)
