"""Aggregate the entire precommitted sample, including any failed streams."""
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from script.write_stream_ocr import sha,save,read


def compare(rows,control):
    x=[Fraction(s['summary']['change']['hits']-s['summary'][control]['hits'],s['n']) for s in rows]
    dist=[sum(v*sign for v,sign in zip(x,signs)) for signs in product((-1,1),repeat=len(x))]
    p=sum(abs(z)>=abs(sum(x)) for z in dist)/len(dist)
    return dict(effect=float(sum(x)/len(x)),p=p,passed=p<.05 and sum(x)>0)


def main(d):
    terminal=read(d/'terminal.json')
    chosen=read(d/'sample.json')['chosen']
    assert list(terminal)==chosen and len(chosen)==6
    items={}
    for k,r in terminal.items():
        root=d/k
        if r['steps'][-1]['exit']!=0:
            items[k]=dict(failed=True,last=r['steps'][-1],log_sha=sha(root/'run.log'))
            continue
        assert len(r['steps'])==3
        seal=read(root/'seal.json')
        route=read(root/'routing_seal.json')
        assert sha(root/'routes.json')==route['sha'] and sha(root/'seal.json')==route['source']
        result=read(root/'report.json')
        read_cache=read(root/'routes.json')
        assert '2083' not in result['cases']
        assert route['n']==len(result['cases'])
        for j,h in seal['receipts'].items():
            assert sha(root/'raw'/f'{int(j):05}.json')==h
        blocks=read(root/'blocks.json')
        arms=result['summary']
        missing=sum(not v['interval'] for v in result['cases'].values())
        assert all(v['n']==route['n']-missing for v in arms.values())
        for a in ('change','periodic','union'):
            for u,v in result['cases'].items():
                assert v['added'][a]==read_cache[u]['arms'][a]['added']
            arms[a]['proposed_count']=sum(len(v['added'][a]) for v in result['cases'].values())
            arms[a]['proposed_cases']=sum(bool(v['added'][a]) for v in result['cases'].values())
        items[k]=dict(n=route['n']-missing,missing=missing,blocks=len(blocks),summary=arms,failed=False,
                      unique_frames=len(seal['receipts']),costs=route['costs'],seconds=seal['seconds'])
    complete=all(not r['failed'] and r['n']>0 for r in items.values())
    tests={a:compare(items.values(),a) for a in ('periodic','base')} if complete else {}
    result=dict(complete=complete,tests=tests,passed=complete and all(v['passed'] for v in tests.values()),items=items)
    save(d/'report.json',result)
    print(complete,tests)


if __name__=='__main__':
    main(Path(sys.argv[1]))
