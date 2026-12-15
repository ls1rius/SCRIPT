"""Check the frozen calls before pairing answers against the original M archive."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

from script.run_haven_paired import paired_inputs, read, save, sha, replay_packets
from script.audit_haven_probe import replay_case


def check(d, *, partial=False):
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(3)
    cfg,index,tape,jobs = paired_inputs(d)
    assert jobs==read(d/'jobs.json')
    _,times,refs = replay_packets(tape)
    lookup = dict(zip(times,refs,strict=True))
    proc = AutoProcessor.from_pretrained(cfg['model'],local_files_only=True)
    done = {} if partial else read(d/'done.json')['seals']
    if not partial:
        assert set(done)=={f'{arm}/{u}' for arm in ('text','tools') for u in jobs}
    rows = {}
    for arm in ('text','tools'):
        root = d/arm
        if not partial:
            assert {f.name for f in root.iterdir()}==set(jobs)
        for uid,question in jobs.items():
            folder = root/uid
            if partial and not (folder/'seal.json').exists():
                continue
            if not partial:
                assert sha(folder/'seal.json')==done[f'{arm}/{uid}']
            result,calls = replay_case(folder,question,index,times,lookup,proc,tools=arm=='tools')
            output = read(folder/'final.output.json')
            reused = output.get('reused')
            if arm=='tools':
                peer = d/'text'/uid
                assert sha(folder/'initial.trace.json')==sha(peer/'initial.trace.json')
                if result['actions']==0:
                    assert reused=='text' and sha(folder/'final.input.json')==sha(peer/'final.input.json')
                    assert output==dict(read(peer/'final.output.json'),reused='text')
                else:
                    assert reused is None
            else:
                assert reused is None
            frames = [f[0] for tag,call in calls.items() if call['frames']
                      for f in read(folder/(tag+'.input.json'))['frames']]
            rows.setdefault(uid,{})[arm] = dict(**result,frames=frames,
                calls=len(calls),tokens=sum(x['tokens'] for x in calls.values()),
                final_tokens=calls['final']['tokens'],seconds=None if reused else calls['final']['seconds'],
                elapsed=read(folder/'result.json')['elapsed'],reused=bool(reused))
    return rows


def compare(rows, a, b):
    changes = {u:int(r[a]['correct'])-int(r[b]['correct']) for u,r in rows.items()}
    values = list(changes.values())
    return dict(gain=values.count(1),loss=values.count(-1),net=sum(values),changes=changes)


def summary(rows):
    report = dict(n=len(rows))
    for arm in ('M','text','tools'):
        items = [r[arm] for r in rows.values()]
        seconds = [i['seconds'] for i in items if i['seconds'] is not None]
        report[arm] = dict(correct=sum(i['correct'] for i in items),
            tokens=mean(i['tokens'] for i in items),final_tokens=mean(i['final_tokens'] for i in items),
            seconds=mean(seconds) if seconds else None,timed=len(seconds))
    report['tools_vs_text'] = compare(rows,'tools','text')
    report['tools_vs_M'] = compare(rows,'tools','M')
    report['text_vs_M'] = compare(rows,'text','M')
    tools = [r['tools'] for r in rows.values()]
    visual = [x for x in tools if x['frames']]
    hits = sum(r['hit'] is True for r in visual)
    report.update(stops=dict(Counter(i['stop'] for i in tools)),visual=len(visual),
        observed_hits=hits,visual_labeled=sum(r['hit'] is not None for r in visual),
        mean_frames=mean(len(i['frames']) for i in tools),mean_calls=mean(i['calls'] for i in tools),
        reused=sum(i['reused'] for i in tools),
        signal=report['tools_vs_text']['net']>0 and hits>0)
    return report


def score(d):
    rows = check(d)
    spec = read(d/'design.json')
    key = read(Path(spec['index'])/'design.json')['key']
    history = read(Path(spec['history'])/'rows.json')
    intervals = read(Path(spec['intervals']))
    for u,r in rows.items():
        prev = history[u]
        old = prev['route']
        assert prev['key']==key and old['arm']=='M' and sha(Path(old['path']))==old['sha']
        gold = 'ABCD'[prev['gold']]
        r['M'] = dict(answer='ABCD'[old['pred'][0]],seconds=old['seconds'],tokens=old['tokens'],
                      final_tokens=old['tokens'])
        for a in ('M','text','tools'):
            r[a]['correct'] = r[a]['answer']==gold
        r['gold'] = gold
        r['tools']['hit'] = None
        if u in intervals:
            assert intervals[u]['key']==key
            lo,hi = intervals[u]['interval']
            r['tools']['hit'] = any(lo<=t<hi for t in r['tools']['frames'])
    report = summary(rows)
    save(d/'cases.json',rows)
    save(d/'report.json',report)
    save(d/'report-seal.json',{n:sha(d/n) for n in ('done.json','cases.json','report.json')})
    print(report)


if __name__=='__main__':
    score(Path(sys.argv[1]))
