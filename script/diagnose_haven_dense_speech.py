"""Diagnostics after AV scoring. Intervals never determine the answer or retrieval."""
from pathlib import Path
from statistics import mean
import sys

from script.run_haven_paired import read, save, checked, sha


def coverage(row, interval):
    if row['dialogue'] is None:
        return 'silent'
    if interval is None:
        return 'unannotated'
    lo,hi = interval
    assert 0<=lo<hi
    visual = any(lo<=t<hi for t in row['times'])
    audio = any(c['start']<hi and lo<c['end'] for c in row['dialogue']['selected'])
    return ('both' if audio else 'visual') if visual else ('audio' if audio else 'neither')


def summarize(group):
    delta = [r['delta'] for r in group]
    return dict(n=len(group),m=sum(r['m'] for r in group),av=sum(r['av'] for r in group),
                wins=delta.count(1),losses=delta.count(-1),net=sum(delta),
                changed=sum(r['changed'] for r in group),
                tie_delta=sum(r['tie_delta'] for r in group),
                added_tokens=mean(r['added_tokens'] for r in group) if group else None)


def diagnose(d,intervals,quality):
    source = Path(read(d/'design.json')['parent'])
    seal = read(d/'report-seal.json')
    results = checked(d,'cases.json',seal['cases.json'])
    videos = checked(d,'videos.json',seal['videos.json'])
    primary = checked(d,'report.json',seal['report.json'])
    done = checked(source,'done.json',seal['done.json'])
    costs = checked(source,'retrieval.json',done['retrieval'])
    plan = checked(source,'plan.json',costs['plan'])
    history = read(Path(read(source/'design.json')['history'])/'rows.json')
    labels = read(intervals)
    quality = read(quality)['streams']
    assert results.keys()==plan.keys() and len(plan)==276 and len(labels)==274 and labels.keys()<=plan.keys()
    records = {}
    for u,r in results.items():
        p = plan[u]
        key = p['key']
        assert key==r['key']==history[u]['key']
        if u in labels:
            assert labels[u]['key']==key
        group = coverage(p,labels.get(u,{}).get('interval'))
        flags = {}
        if r['transcribed']:
            chunks=p['dialogue']['selected']
            assert len(chunks)==3 and len({c['chunk'] for c in chunks})==3
            for c in chunks:
                name=str(c['chunk'])
                if name in quality[key]['flags']:
                    flags[name]=quality[key]['flags'][name]
        m,av=r['M'],r['av']
        if not r['transcribed']:
            assert m==av and group=='silent'
        records[u]=dict(key=key,types=history[u]['types'],group=group,flags=flags,
            m=m['correct'],av=av['correct'],delta=int(av['correct'])-int(m['correct']),
            changed=m['answer']!=av['answer'],tie_delta=av['tie_credit']-m['tie_credit'],
            added_tokens=av['tokens']-m['tokens'])
    rows=list(records.values())
    overall=summarize(rows)
    for k in ('net','wins','losses','n'):
        assert primary[k]==overall[k]
    categories=sorted({tag for r in rows for tag in r['types']})
    by_type={t:summarize([r for r in rows if t in r['types']]) for t in categories}
    by_group={g:summarize([r for r in rows if r['group']==g]) for g in
              ('both','audio','visual','neither','unannotated','silent')}
    assert sum(c['n'] for c in by_group.values())==len(rows)
    by_flag={name:summarize([r for r in rows if r['group']!='silent' and bool(r['flags'])==v])
             for v,name in [(True,'flagged'),(False,'clean')]}
    by_video={k:summarize([r for r in rows if r['key']==k]) for k in videos}
    for k,v in by_video.items():
        assert v['net']==videos[k]['net']
    leave_one=[overall['net']-v['net'] for v in by_video.values()]
    report=dict(overall=overall,by_type=by_type,by_group=by_group,by_flag=by_flag,by_video=by_video,
                leave_one_net=[min(leave_one),max(leave_one)],
                wins=[u for u,r in records.items() if r['delta']==1],
                losses=[u for u,r in records.items() if r['delta']==-1])
    save(d/'diagnostic-cases.json',records)
    save(d/'diagnostic.json',report)
    save(d/'diagnostic-seal.json',{k:sha(d/k) for k in
        ('diagnostic.json','diagnostic-cases.json','report-seal.json','diagnostic.sha')})
    print(overall)


if __name__=='__main__':
    diagnose(*map(Path,sys.argv[1:]))
