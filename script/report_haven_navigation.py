"""Post-hoc retrieval attribution. Never imported by readers or retrieval."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

from script.run_qwen_memory import read,save,sha


def summarize(rows):
    n=len(rows)
    if not n:
        return dict(n=0)
    out=dict(n=n)
    for arm in ['M','text','tools']:
        out[arm]=dict(correct=sum(r[arm]['correct'] for r in rows),
                      tie_mean=sum(r[arm]['tie'] for r in rows))
    for arm,base in [('tools','text'),('tools','M'),('text','M')]:
        diffs=[int(r[arm]['correct'])-int(r[base]['correct']) for r in rows]
        out[arm+'_'+base]=dict(gains=diffs.count(1),losses=diffs.count(-1),net=sum(diffs))
    return out


def measure(item, selected, index, clips, interval):
    lo,hi=interval
    if not lo<hi:
        raise ValueError('empty interval')
    def inside(t):
        return lo<=t<hi
    spans=[index[x['id']]['span'] for x in selected]
    overlaps=[i for i,(a,b) in enumerate(spans,1) if a*30<hi and b*30>lo]
    samples=[i for i,(a,b) in enumerate(spans,1)
             if any(inside(t) for clip in clips[a:b] for t in clip['times'])]
    whole=any(inside(t) for c in clips for t in c['times'])
    frames=item['frames']
    return dict(initial_clip=bool(overlaps),initial_sample=bool(samples),stored=whole,
                first_overlap=overlaps[0] if overlaps else None,
                visual_hit=any(map(inside,frames)) if frames else None,
                window_miss_seconds=min((max(lo-t,t-hi,0) for t in frames),default=None))


def analyze(d):
    design=read(d/'design.json')
    base=Path(design['base'])
    seal=read(base/'report-seal.json')
    assert all(sha(base/f)==h for f,h in seal.items())
    cases=read(base/'cases.json')
    cfg=read(base/'design.json')
    hist=read(Path(cfg['history'])/'rows.json')
    source=Path(cfg['index'])
    assert sha(source/'index.json')==read(source/'index-seal.json')['index.json']
    index=read(source/'index.json')['records']
    mem=Path(read(source/'design.json')['memory'])
    assert sha(mem)==read(source/'source.json')['source']
    clips=read(mem)['clips']
    intervals=read(Path(cfg['intervals']))
    jobs=read(base/'jobs.json')
    assert jobs.keys()==cases.keys() and len(jobs)==22
    out={}
    for u,r in cases.items():
        a=r['tools']
        record=dict(stop=a['stop'],visual=bool(a['frames']),actions=a['actions'])
        initial=read(base/'tools'/u/'initial.trace.json')
        assert initial['query']==jobs[u]
        if u in intervals:
            target=intervals[u]['interval']
            pos=measure(a,initial['selected'],index,clips,target)
            assert pos['visual_hit']==a['hit'] or (not a['frames'] and not a['hit'])
            record.update(pos,interval=target)
        record['M']=dict(correct=r['M']['correct'],tie=mean(hist[u]['route']['correct']))
        g='ABCD'.index(r['gold'])
        for key in ('text','tools'):
            vals=r[key]['original']
            best=[i for i,x in enumerate(vals) if x==max(vals)]
            record[key]=dict(correct=r[key]['correct'],tie=int(g in best)/len(best),
                             answer=r[key]['answer'],ties=len(best))
            assert record[key]['correct']==(best[0]==g)
        record['delta']=int(record['tools']['correct'])-int(record['text']['correct'])
        record['initial_ids']=[x['id'] for x in initial['selected']]
        out[u]=record
    rows=list(out.values())
    report={'all':summarize(rows)}
    for k in ('stored','initial_clip','initial_sample','visual','visual_hit','stop'):
        report[k]={str(v):summarize([r for r in rows if r.get(k)==v])
                   for v in sorted(set(r.get(k) for r in rows),key=str)}
    report['funnel']=dict(Counter(
        'no_interval' if 'interval' not in r else
        'outside_initial_clips' if not r['initial_clip'] else
        'not_replayed' if not r['visual'] else
        'replayed_hit' if r['visual_hit'] else 'replayed_elsewhere'
        for r in rows))
    report['flips']={u:v['delta'] for u,v in out.items() if v['delta']}
    save(d/'items.json',out)
    save(d/'report.json',report)
    print(report['all'],report['funnel'],report['flips'])


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
