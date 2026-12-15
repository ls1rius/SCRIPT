"""Closed-run QA comparison by scan, conditioning random replay on the image budget."""
from pathlib import Path
from collections import defaultdict
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.run_ovo_reader import read,save,sha
from script.report_mid_ties import exact_flip

ARMS='SDPGT'


def test(rows):
    groups=defaultdict(list)
    scans=defaultdict(int)
    rng=np.random.default_rng(12142026)
    for r in rows:
        a=r['arms']
        delta=a['P']['correct']-a['S']['correct']
        scans[r['video']]+=delta*r['trigger']
        groups[r['video'],r['k']].append((delta,r['trigger']))
    n=len(scans)
    diff=np.array(list(scans.values()),dtype=int)
    cnt=np.array([sum(r['video']==v for r in rows) for v in scans])
    draws=rng.integers(n,size=(10000,n))
    boot=diff[draws].sum(axis=1)/cnt[draws].sum(axis=1)
    ci=np.quantile(boot,[.025,.975]).tolist()
    actual=int(diff.sum())
    null=np.zeros(50000,dtype=int)
    movable=effective=0
    for vals in groups.values():
        changes,flags=zip(*vals)
        k=sum(flags)
        if k==0 or k==len(vals):
            null+=sum(changes) if k else 0
            continue
        movable+=1
        effective+=int(len(set(changes))>1)
        ix=np.argpartition(rng.random((len(null),len(vals))),k-1,axis=1)[:,:k]
        null+=np.array(changes)[ix].sum(axis=1)
    return dict(n=len(rows),scans=n,net=actual,ci=ci,p=float(exact_flip(diff.tolist())),
                random_net=float(null.mean()),random_p=float((1+(null>=actual).sum())/(len(null)+1)),
                movable_strata=movable,effective_strata=effective)


def summary(rows):
    out={}
    for a in ARMS:
        vals=[v['arms'][a] for v in rows]
        out[a]=dict(n=len(rows),correct=sum(r['correct'] for r in vals),
                    new_frames=sum(r['non_sparse'] for r in vals),total_frames=sum(r['n'] for r in vals),
                    gain_by_gate=sum(v['arms']['G']['correct']>v['arms'][a]['correct'] for v in rows),
                    loss_by_gate=sum(v['arms']['G']['correct']<v['arms'][a]['correct'] for v in rows),
                    **{k:float(np.mean([r[k] for r in vals])) for k in ('seconds','prep','tokens','image_tokens')})
    return out


def report(d,mode):
    src=Path(read(d/'design.json')['source'])
    raw=Path(read(src/'design.json')['prior'])/'raw.json'
    assert sha(raw)=='dc4a90daf26764dc8ab8b228ea4af864ba2ea50c2833ead8c9af6573f78ccf97'
    meta={str(v['id']):v for v in read(raw)}
    base=src/mode
    prior=read(base/'report.json')
    root=d/mode
    assert sha(root/'done.json')==read(d/'done.json')['outputs'][mode]
    for key in ('done.json','seal.json'):
        for name,h in read(root/key)['sha'].items():
            assert sha(root/name)==h
    assert sha(base/'seal.json')==read(root/'seal.json')['prior']
    req=read(root/'requests.json')
    pred=read(root/'predictions.json')
    images=read(root/'archive.json')
    assert req.keys()==pred.keys()
    rows=[]
    excluded=[]
    expected=set()
    for uid,r in req.items():
        ref=meta[uid]
        assert ref['question']==r['text'] and ref['options']==r['options'] and ref['video']==r['video']
        assert ref['task'] in ('EPM','HLD') and 0<=ref['gt']<len(r['options'])
        scores={}
        for arm in ARMS:
            owner=r['aliases'][arm]
            raw_out=pred[uid][owner]
            indices=r['views'][owner]
            prefix=f'{uid}-{owner}'
            expected.update((prefix+'.in.json',prefix+'.out.json'))
            inp=read(root/'raw'/(prefix+'.in.json'))
            assert read(root/'raw'/(prefix+'.out.json'))==raw_out
            assert inp['indices']==indices and inp['sha']==[images[r['video']]['views'][str(j)]['sha'] for j in indices]
            assert len(indices)==(0 if arm=='T' else r['k'])
            assert raw_out['image_tokens']==144*len(indices)
            assert raw_out['pred']==np.argmax(raw_out['logits'][:len(r['options'])])
            scores[arm]=dict(owner=owner,n=len(indices),non_sparse=sum(j%4!=0 for j in indices),
                             correct=int(raw_out['pred']==ref['gt']),
                             **{k:raw_out[k] for k in ('pred','seconds','prep','tokens','image_tokens')})
        assert len({scores[a]['tokens'] for a in 'SDPG'})==1
        assert scores['G']==scores['P' if r['trigger'] else 'S']
        if r['video'] in prior['isolation']['exclude']:
            excluded.append(uid)
            continue
        rows.append(dict(uid=uid,video=r['video'],task=ref['task'],k=r['k'],trigger=r['trigger'],arms=scores))
    assert {p.name for p in (root/'raw').iterdir()}==expected
    agg=summary(rows)
    tests=test(rows)
    assert tests['net']==agg['G']['correct']-agg['S']['correct']
    passed=tests['ci'][0]>0 and tests['p']<.05 and tests['random_p']<.05 and agg['G']['new_frames']<agg['P']['new_frames']
    result=dict(summary=agg,tests=tests,excluded=excluded,triggers=sum(r['trigger'] for r in rows),
                unique_calls=len(expected)//2,passed=passed,rows=rows,
                by_task={t:summary([r for r in rows if r['task']==t]) for t in ('EPM','HLD')})
    save(root/'report.json',result)
    print(mode,tests,passed)


if __name__=='__main__':
    d=Path(sys.argv[1])
    assert read(d/'control/queue_status.json')['state']=='complete'
    for mode in ('dev','test'):
        report(d,mode)
