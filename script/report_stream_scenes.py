"""Post-seal comparison. No annotations enter either observation or scoring."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script_core.stream_scene_score import score_interval, top_cuts, events
from script_core.stream_scene_trace import clips, windows, reconcile, decode


def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(f):
    return json.loads(f.read_text())


def summarize(rows):
    out={}
    for k in rows[0]['metrics']:
        part=[x['metrics'][k] for x in rows]
        out[k]=dict(n=len(part),contained=sum(v['contained'] for v in part),
                    iou=float(np.mean([v['best_iou'] for v in part])))
    return out


def measure(d, scorer):
    cfg=read(d/'design.json')
    writer=Path(cfg['writer'])
    for root in (writer,scorer):
        assert read(root/'control/queue_status.json')['state']=='complete'
    seal=read(writer/'seal.json')
    assert seal==read(scorer/'sources.json')
    second=read(scorer/'seal.json')
    for name,h in second['sha'].items():
        assert sha(scorer/name)==h
    labels=Path(cfg['labels'])
    assert sha(labels)==cfg['label_sha']
    metadata=read(labels)['rows']
    dense=Path(read(writer/'design.json')['source'])
    details={}
    cases=[]
    for key,h in seal['streams'].items():
        root=writer/key
        assert sha(root/'sealed.json')==h
        rec=read(root/'sealed.json')
        scored=read(scorer/key/'sealed.json')
        tape=dense/'tapes'/key
        assert sha(tape)==rec['source']['sha']
        seg=rec['segments']
        n=len(seg)
        with tape.open('rb') as f:
            for i,(row,refs) in enumerate(zip(seg,clips(tape),strict=True)):
                assert i==row['index']
                original=read(root/(row['call']+'.output.json'))['results'][row['row']]
                assert original['text']==row['raw']
                assert decode(row['raw'],len(refs))==row['parsed']
                for r,ref in zip(row['frames'],refs,strict=True):
                    f.seek(ref['offset'])
                    assert r==dict(ref,jpeg_sha=hashlib.sha256(f.read(ref['size'])).hexdigest())
        assert rec['cuts']==reconcile(rec['windows'])
        feature=dense/'shards/s0'/f'{key}.npz'
        assert sha(feature)==read(dense.parent/'verified'/f'{key}.json')['input']
        with np.load(feature) as z:
            x=z['keys'].astype(float)
            bins=z['ts']//30000
        assert len(x)==rec['source']['n'] and bins.max()+1==n
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        means=np.stack([x[bins==i].mean(0) for i in range(n)])
        means/=np.linalg.norm(means,axis=1,keepdims=True)
        diff=1-(means[1:]*means[:-1]).sum(1)
        scores={}
        overlap=[]
        flips=[]
        for (lo,hi),w in zip(windows(n),scored['trace'],strict=True):
            assert w['span']==[lo,hi]
            for base in range(1,hi-lo,2):
                stem=scorer/key/f'w{lo:03}-b{base:02}'
                raw=read(stem.with_suffix('.out.json'))['logits']
                for j,(i,rev) in enumerate(read(stem.with_suffix('.in.json'))['batch']):
                    a,b=raw[j]
                    assert w['signed'][str(lo+i)][int(rev)]==(b-a if rev else a-b)
            for i in range(lo+1,hi):
                a,b=w['signed'][str(i)]
                flips.append((a>0)!=(b>0))
                if i in scores:
                    overlap.append((scores[i]>0)!=((a+b)>0))
                scores[i]=(a+b)/2
            assert top_cuts(scores,hi)==w['cuts']
        assert scored['cuts']==top_cuts(scores,n)
        count=len(scored['cuts'])
        starts=dict(single=list(range(n)),strict=rec['cuts'],semantic=scored['cuts'],
                    equal=[(2*j*n+count)//(2*count) for j in range(count)],
                    visual=top_cuts(dict(enumerate(diff,1)),n),
                    shifted=top_cuts({i:scores[1+(i-1+n//2)%(n-1)] for i in scores},n))
        bounds={k:[i*30 for i in ids]+[len(x)] for k,ids in starts.items()}
        subset=[]
        for r in metadata:
            if r['key']!=key or r['clock'] or not r['interval']:
                continue
            metrics={k:score_interval(v,*r['interval']) for k,v in bounds.items()}
            subset.append(dict(key=key,uid=r['uid'],interval=r['interval'],metrics=metrics))
        cases.extend(subset)
        details[key]=dict(n=n,valid=sum(events(r) is not None for r in seg),
            strict_valid=sum(r['parsed'] is not None for r in seg),
            strict_windows=sum(r['parsed'] is not None for r in rec['windows']),
            windows=len(rec['windows']),overlap_flips=[sum(overlap),len(overlap)],
            order_flips=[sum(flips),len(flips)],bounds=bounds,visual_delta=diff.tolist(),
            margins=scores,summary=summarize(subset) if subset else None)
    pooled=summarize(cases)
    valid=sum(v['valid'] for v in details.values())/sum(v['n'] for v in details.values())
    passed=valid>=.95 and all(pooled['semantic'][m]>pooled[k][m]
        for m in ('contained','iou') for k in ('equal','visual','shifted'))
    result=dict(pooled=pooled,valid=valid,passed=passed,details=details,cases=cases)
    with (d/'report.json').open('x') as f:
        json.dump(result,f,indent=2)
    print(pooled,valid,passed)


if __name__=='__main__':
    measure(*map(Path,sys.argv[1:]))
