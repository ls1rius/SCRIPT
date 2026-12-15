"""Blind paired observations and duration-matched replay audit."""
from collections import Counter,defaultdict
from fractions import Fraction
from math import comb
from pathlib import Path
import sys
from write_stream_ocr import read,save,sha


def random_gains(rows):
    strata=defaultdict(list)
    for v in rows:strata[v['frames']].append(v)
    pmf={0:Fraction(1)}
    for group in strata.values():
        n=len(group)
        k=sum(v['trigger'] for v in group)
        a=sum(v['useful'] for v in group)
        new=defaultdict(Fraction)
        for i in range(max(0,k+a-n),min(k,a)+1):
            for x,p in pmf.items():
                new[x+i]+=p*Fraction(comb(a,i)*comb(n-a,k-i),comb(n,k))
        pmf=new
    assert sum(pmf.values())==1
    got=sum(v['trigger'] and v['useful'] for v in rows)
    return dict(got=got,expected=float(sum(k*p for k,p in pmf.items())),
                tail=float(sum(p for k,p in pmf.items() if k>=got)),pmf={k:str(p) for k,p in pmf.items()})


def load_labels(d,stage):
    order=read(d/f'{stage}-order.json')
    labels={}
    for row in (d/f'{stage}.tsv').read_text().splitlines():
        idx,l,reason=row.split('\t')
        i=order[int(idx)]
        assert i not in labels and l in ('A','B','C','U') and reason.strip()
        labels[i]=dict(view=int(idx),label=l,reason=reason)
    assert sorted(labels)==list(range(40))
    return labels


def main(d):
    cfg=read(d/'design.json')
    loc=Path(cfg['local'])
    assert sha(loc/'routes.json')==read(loc/'seal.json')['sha']
    routes=read(loc/'routes.json')
    old=load_labels(d,'small')
    new=load_labels(d,'reviewed')
    native=read(d/'seal.json')
    manifest=read(d/'review/rows.json')
    assert len(native)==20 and len(manifest)==40
    assert {v['key'][:-2] for v in manifest}==set(read(loc/'seal.json')['parents'][62:82])
    rows=[]
    for i,v in enumerate(manifest):
        key=v['key']
        seq=native[key]
        score=seq['scores'][str(i)]
        assert sha(d/f'{i}.npy')==score['sha']
        lo,hi=score['lo'],score['hi']
        assert all(t in seq['requested'] for t in range(lo,hi+1))
        links=routes[key]['linked']
        assert links['links'][v['peak']]==v['indices']
        sift=links['values'][v['peak']]['support']
        jump=score['concentration']>=.8
        signals=dict(combined='B' if jump and not sift else 'same' if sift and not jump else 'U',
                     jump='B' if jump else 'same',sift='same' if sift else 'B')
        a,b=old[i]['label'],new[i]['label']
        trigger=a=='U'
        conflict=a!=b and 'U' not in (a,b)
        useful=b in ('A','B') and a!=b
        rows.append(dict(**v,id=i,small=old[i],reviewed=new[i],conflict=conflict,trigger=trigger,useful=useful,
                         frames=hi-lo+1,times=[seq['clocks'][j][2] for j in [lo,(lo+hi)//2,hi]],
                         signal=signals,concentration=score['concentration'],support=sift,
                         action='review' if trigger else 'keep',stop='fixed three views' if trigger else 'initial definite'))
    stats=random_gains(rows)
    transitions=Counter(v['small']['label']+v['reviewed']['label'] for v in rows)
    counts=Counter(v['reviewed']['label'] for v in rows)
    swaps=[v['id'] for v in rows if v['conflict']]
    triggers=[v for v in rows if v['trigger']]
    eligible=[v for v in rows if v['reviewed']['label']!='U']
    alg={}
    for s in signals:
        correct=[]
        fp=[]
        abstain=[]
        for v in eligible:
            b=v['reviewed']['label']
            y=v['signal'][s]
            if y=='U':abstain.append(v['id'])
            elif (b=='B')==(y=='B'):correct.append(v['id'])
            elif y=='B':fp.append(v['id'])
        alg[s]=dict(correct=len(correct),total=len(eligible),false_B=fp,abstain=abstain)
    enough=min(counts['A'],counts['B'],len(triggers),40-len(triggers))>=5 and len(swaps)>=3
    passed=enough and stats['tail']<.05 and not swaps
    auto=alg['combined']['correct']>max(alg[k]['correct'] for k in ('jump','sift')) and not alg['combined']['false_B']
    summary=dict(transitions=dict(transitions),reviewed=dict(counts),conflicts=swaps,eligible=enough,
                 selected=len(triggers),selected_frames=sum(v['frames'] for v in triggers),
                 selected_seconds=sum(v['times'][-1]-v['times'][0] for v in triggers),
                 total_frames=sum(len(r['requested']) for r in native.values()),
                 decoded=sum(len(r['clocks']) for r in native.values()),wall=sum(r['seconds'] for r in native.values()),
                 random=stats,passed=passed,signals=alg,auto_pass=auto)
    print(summary)
    save(d/'report.json',dict(summary=summary,rows=rows))


if __name__=='__main__':main(Path(sys.argv[1]))
