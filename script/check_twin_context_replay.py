"""Check automatic context decisions on separately sealed visual judgments."""
import sys
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction
from math import comb
from write_stream_ocr import read,save,sha


def random_tail(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['frames']].append(r)
    pmf={0:Fraction(1)}
    obs=sum(r['net'] for r in rows if r['trigger'])
    for group in groups.values():
        counts=Counter(r['net'] for r in group)
        k=sum(r['trigger'] for r in group)
        updated=defaultdict(Fraction)
        for gains in range(min(k,counts[1])+1):
            for losses in range(min(k-gains,counts[-1])+1):
                other=k-gains-losses
                if other>counts[0]:continue
                ways=comb(counts[1],gains)*comb(counts[-1],losses)*comb(counts[0],other)
                for s,p in pmf.items():
                    updated[s+gains-losses]+=p*Fraction(ways,comb(len(group),k))
        pmf=updated
    assert sum(pmf.values())==1
    return dict(net=obs,expected=float(sum(i*p for i,p in pmf.items())),
                tail=float(sum(p for i,p in pmf.items() if i>=obs)),mass={i:str(p) for i,p in pmf.items()})


def signflip(rows):
    totals=Counter()
    for r in rows:
        if r['trigger']:totals[r['key'][:-2]]+=r['net']
    mass=Counter({0:1})
    for v in totals.values():
        new=Counter()
        for s,n in mass.items():
            new[s-v]+=n
            new[s+v]+=n
        mass=new
    obs=sum(totals.values())
    return sum(n for i,n in mass.items() if abs(i)>=abs(obs))/sum(mass.values())


def predict(d):
    cfg=read(d/'design.json')
    src=Path(cfg['local'])
    assert sha(src/'routes.json')==read(src/'seal.json')['sha']
    routes=read(src/'routes.json')
    source=read(d/'seal.json')
    gate=read(d/'gate.json')
    rows=read(d/'review/rows.json')
    assert len(rows)==60 and len(source)==30 and set(read(src/'seal.json')['parents'][82:112])=={v['key'][:-2] for v in rows}
    out=[]
    for i,v in enumerate(rows):
        k=v['key']
        native=source[k]
        x=native['scores'][str(i)]
        assert sha(d/f'{i}.npy')==x['sha']
        lo,hi=x['lo'],x['hi']
        assert all(j in native['requested'] for j in range(lo,hi+1))
        r=gate[str(i)]
        links=routes[k]['linked']
        assert links['links'][v['peak']]==v['indices']
        support=links['values'][v['peak']]['support']
        abrupt=x['concentration']>=.6
        revised='B' if abrupt and not support else 'same'
        initial=r['first']
        pred=dict(first=initial,full=revised,
                  adaptive=revised if r['trigger'] else initial,
                  local=('same' if support else 'B') if r['trigger'] else initial,
                  temporal=('B' if abrupt else 'same') if r['trigger'] else initial)
        out.append(dict(**r,**v,id=i,frames=hi-lo+1,frame_ids=[lo,hi],support=support,
                        times=[native['clocks'][j][2] for j in (lo,(lo+hi)//2,hi)],
                        concentration=x['concentration'],pred=pred,
                        stop='one closed pair' if r['trigger'] else 'no replay'))
    save(d/'pred.json',out)


def score(d):
    rows=read(d/'pred.json')
    order=read(d/'reviewed-order.json')
    seen=set()
    for line in (d/'reviewed.tsv').read_text().splitlines():
        pos,label,reason=line.split('\t')
        i=order[int(pos)]
        assert i not in seen and label in ('A','B','C','U') and reason.strip()
        seen.add(i)
        r=rows[i]
        credit={k:int(label!='U' and ((label=='B')==(v=='B'))) for k,v in r['pred'].items()}
        r.update(pos=int(pos),label=label,reason_review=reason,credit=credit,net=credit['full']-credit['first'])
    assert seen==set(range(60))
    labels=Counter(r['label'] for r in rows)
    stats={}
    for name in rows[0]['pred']:
        hits=[r for r in rows if r['credit'][name]]
        stats[name]=dict(correct=len(hits),gain=[r['id'] for r in hits if not r['credit']['first']],
                         loss=[r['id'] for r in rows if r['credit']['first'] and not r['credit'][name]],
                         false_switch=[r['id'] for r in rows if r['label'] in ('A','C') and r['pred'][name]=='B'])
    rand=random_tail(rows)
    p=signflip(rows)
    selected=[r for r in rows if r['trigger']]
    enough=min(len(selected),60-len(selected),labels['B'],labels['A']+labels['C'])>=5
    passed=enough and p<.05 and rand['net']>max(0,rand['expected']) and rand['tail']<.05
    native=read(d/'seal.json')
    totals=dict(n=len(rows)-labels['U'],labels=dict(labels),stats=stats,eligible=enough,passed=passed,
                triggers=len(selected),requested=sum(r['frames'] for r in selected),
                duration=sum(r['times'][-1]-r['times'][0] for r in selected),
                actual=sum(len(x['requested']) for x in native.values()),
                decoded=sum(len(x['clocks']) for x in native.values()),seconds=sum(x['seconds'] for x in native.values()),
                random=rand,sign_p=p)
    save(d/'report.json',dict(summary=totals,rows=rows))
    print(totals)


if __name__=='__main__':{'predict':predict,'score':score}[sys.argv[2]](Path(sys.argv[1]))
