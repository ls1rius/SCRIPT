"""Independent paired report for verified audio availability, with no answer selection."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

from script.run_haven_stage import read,save,sha,checked,stage_spec,verify


def summarize(rows):
    if not rows:
        return dict(n=0)
    diff=Counter()
    result=dict(n=len(rows))
    for name in ('visual','asr'):
        data=[r[name] for r in rows]
        measured=[r for r in data if not r['reused']]
        result[name]=dict(correct=sum(r['correct'] for r in data),
                          tie_mean=sum(r['tie_mean'] for r in data),
                          total_tokens=mean(r['total_tokens'] for r in data),
                          final_tokens=mean(r['final_tokens'] for r in data),
                          timed=len(measured),
                          seconds=mean(r['final_seconds'] for r in measured) if measured else None)
    for r in rows:
        diff[r['key']]+=r['delta']
    return dict(result,videos=len(diff),wins=sum(r['delta']==1 for r in rows),
                losses=sum(r['delta']==-1 for r in rows),net=sum(diff.values()),
                up=sum(v>0 for v in diff.values()),down=sum(v<0 for v in diff.values()),
                video_delta=dict(diff))


def paired(visual,asr,tracks):
    assert visual.keys()==asr.keys()
    records={}
    for uid,v in visual.items():
        a=asr[uid]
        assert a['gold']==v['gold'] and a['key']==v['key'] and not v['reused']
        state=tracks[v['key']]['state']
        assert state in ('transcribed','no audio track')
        if state=='no audio track':
            if not a['reused'] or dict(a,reused=False)!=v:
                raise ValueError('silent source mismatch')
        elif a['reused']:
            raise ValueError('transcribed question was skipped')
        records[uid]=dict(key=v['key'],state=state,visual=v,asr=a,delta=int(a['correct'])-int(v['correct']))
    return records


def run(root,out):
    verify(root,'stage.sha')
    spec=stage_spec(root,'asr')
    path=Path(spec['speech'])
    tracks=checked(path,'speech-seal.json',spec['speech_version'])['videos']
    data={}
    sources={}
    for name in ('visual','asr'):
        folder=root/name
        sources[name]=sha(folder/'score-seal.json')
        seal=read(folder/'score-seal.json')
        data[name]=checked(folder,'cases.json',seal['cases.json'])
        source=checked(folder,'report.json',seal['report.json'])
        assert source['n']==len(data[name])==1549
    rows=paired(data['visual'],data['asr'],tracks)
    assert {r['key'] for r in rows.values()}==tracks.keys() and len(tracks)==103
    all_rows=list(rows.values())
    report=dict(all=summarize(all_rows),sources=sources)
    for state in ('transcribed','no audio track'):
        report[state]=summarize([r for r in all_rows if r['state']==state])
    assert report['all']['net']==report['transcribed']['net']==source['vs_visual']['net']
    assert report['no audio track']['n']==source['reused']
    for arm in ('visual','asr'):
        result=report['all'][arm]
        result.update(target_reached=result['correct']>=852,shortfall=max(0,852-result['correct']),
                      accuracy=result['correct']/1549)
    history=checked(Path(spec['history']),'rows.json',spec['history_sha'])
    split=Path(spec['split'])
    reserve=set(checked(split.parent,split.name,spec['split_sha'])['reserve'])
    report['transcribed_reserve']=summarize([r for r in all_rows if r['key'] in reserve and r['state']=='transcribed'])
    report['transcribed_by_type']={tag:summarize([r for u,r in rows.items()
        if r['state']=='transcribed' and tag in history[u]['types']])
        for tag in sorted({t for u in rows for t in history[u]['types']})}
    save(out/'report.json',report)
    save(out/'changes.json',{u:dict(key=r['key'],state=r['state'],delta=r['delta']) for u,r in rows.items()})
    save(out/'seal.json',{k:sha(out/k) for k in ('report.json','changes.json','freeze.sha')})


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
