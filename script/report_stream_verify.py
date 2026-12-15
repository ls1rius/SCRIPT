"""Audit raw model calls before joining the assistant's screening labels."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_stream_verify import question, CAPTION


def read(p):
    return json.loads(p.read_text())


def stats(rows):
    n=len(rows)
    errors=[r for r in rows if not r['old']]
    good=[r for r in rows if r['old']]
    detect={}
    for arm in ('self','text','far','shift','cited'):
        a=[r['margins'][arm] for r in errors]
        b=[r['margins'][arm] for r in good]
        tp=sum(v<=0 for v in a)
        fp=sum(v<=0 for v in b)
        detect[arm]=dict(tp=tp,fp=fp,miss=len(a)-tp,tn=len(b)-fp,
            balanced=(tp/len(a)+1-fp/len(b))/2,
            auroc=sum((x<y)+0.5*(x==y) for x in a for y in b)/(len(a)*len(b)))
    updates={}
    for arm in ('none','all','flagged','verified'):
        active=[r for r in rows if r['acts'][arm]]
        gains=sum(not r['old'] and r['new'] for r in active)
        losses=sum(r['old'] and not r['new'] for r in active)
        updates[arm]=dict(changes=len(active),gain=gains,loss=losses,
            supported=len(good)+gains-losses,
            subject_drift=sum(not r['retained'] for r in active),
            unsupported_replacements=sum(not r['new'] for r in active))
    expected=len(good)+(updates['all']['supported']-len(good))*len([r for r in rows if r['acts']['verified']])/n
    return dict(n=n,grades=dict(Counter(r['grade'] for r in rows)),detect=detect,
                updates=updates,random_expected=expected)


def review(q,e):
    assert read(q/'control/queue_status.json')['state']=='complete'
    seal=read(q/'seal.json')
    for path,h in seal['sha'].items():
        assert hashlib.sha256((q/path).read_bytes()).hexdigest()==h
    plan=read(q/'plan.json')
    scores=read(q/'scores.json')
    caps=read(q/'captions.json')
    assert len(plan)==len(caps)==48 and len({(r['key'],r['clip']) for r in plan})==48
    costs={}
    for arm in ['caption','text','far','shift','cited','proposal']:
        inputs=sorted((q/'raw').glob(arm+'-*.in.json'))
        seconds=0
        tokens=0
        count=0
        for p in inputs:
            x=read(p)
            y=read(p.with_name(p.name.replace('.in.', '.out.')))
            seconds+=y['seconds']
            for req,m,raw in zip(x['requests'],x['masks'],y['raw'],strict=True):
                tokens+=sum(m)
                i=req['id']
                r=plan[i]
                assert i==(count if arm=='caption' else count//2)
                assert req['sha']==(None if arm=='text' else r[arm if arm in ('shift','far') else 'cited']['jpeg_sha'])
                if arm=='caption':
                    assert req['prompt']==CAPTION and caps[i]['finished']
                else:
                    reverse=count%2
                    assert reverse==req['reverse']
                    claim=caps[i]['text'] if arm=='proposal' else r['claim']
                    assert req['prompt']==question(claim,reverse,arm=='text')
                    a,b=raw
                    assert math.isfinite(a-b) and scores[arm][i][reverse]==(b-a if reverse else a-b)
                count+=1
        assert count==(48 if arm=='caption' else 96)
        costs[arm]=dict(calls=count,mean_tokens=tokens/count,batch_seconds=seconds)
    def labels(name):
        with (e/(name+'.tsv')).open() as f:
            items=list(csv.reader(f,delimiter='\t'))
        assert len(items)==48 and sorted(int(r[0]) for r in items)==list(range(48))
        assert all(r[1] in {'S','U','P'} for r in items)
        return {int(r[0]):r[1:] for r in items}
    old=labels('original')
    proposals=labels('proposal')
    rows=[]
    for i,r in enumerate(plan):
        verdict,keep,_=proposals[i]
        margins={a:sum(x[i])/2 for a,x in scores.items()}
        margins['self']=-1 if r['source']['uncertain'] else 1
        flagged=margins['cited']<=0
        verified=flagged and margins['proposal']>0
        rows.append(dict(id=i,key=r['key'],source=r['source']['mention'],grade=old[i][0],
            proposal_grade=verdict,old=old[i][0]=='S',new=verdict=='S' and keep=='1',
            retained=keep=='1',margins=margins,acts=dict(none=False,all=True,flagged=flagged,verified=verified),
            decision='keep' if not flagged else 'replace' if verified else 'unresolved',
            basis='signed support margins over both letter maps, threshold zero'))
    groups={k:stats([r for r in rows if r['key']==k]) for k in sorted({r['key'] for r in rows})}
    total=stats(rows)
    total['random_expected']=sum(v['random_expected'] for v in groups.values())
    detection=all(s['detect']['cited']['balanced']>max(.5,s['detect']['far']['balanced'],
                   s['detect']['shift']['balanced']) for s in [total,*groups.values()])
    writeback=all(s['updates']['verified']['supported']>max(s['updates']['none']['supported'],
                  s['random_expected']) for s in groups.values()) and total['updates']['verified']['loss']<=1
    out=dict(detection=detection,writeback=writeback,default_write=detection and writeback,
             costs=costs,groups=groups,total=total,rows=rows)
    with (e/'report.json').open('x') as f:
        json.dump(out,f,indent=2)
    print(detection,writeback,total)
    for k,s in groups.items():
        print(k,s['detect']['cited'],s['updates']['verified'],s['random_expected'])

if __name__=='__main__':
    review(*map(Path,sys.argv[1:]))
