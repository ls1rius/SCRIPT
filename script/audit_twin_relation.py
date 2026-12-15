"""Exploratory pre-score visual review, no tuning or benchmark ground truth."""
import json
import sys
from pathlib import Path
from collections import Counter
import numpy as np


def review(root):
    d=root/'review'
    items=json.loads((d/'rows.json').read_text())
    labels=[v.split('\t',2) for v in (d/'labels.tsv').read_text().splitlines()]
    assert len(items)==len(labels)==24
    routes=json.loads((root/'routing.json').read_text())
    out=[]
    for i,(row,(idx,category,reason)) in enumerate(zip(items,labels)):
        assert int(idx)==i and category in 'ABCD'
        route=routes[row['key']]
        p=route['probs']['linked'][row['peak']]
        offset=route['offset']
        src=root/'raw'/f'{offset:04}'
        a=row['peak']*2
        original=json.loads(src.with_suffix('.in.json').read_text())['requests'][a:a+2]
        assert all(v['indices']==row['indices'] and v['key']==row['key'] and v['arm']=='linked'
                   and row['stem'] in v['prompt'] for v in original)
        raw=json.loads(src.with_suffix('.out.json').read_text())['raw'][a:a+2]
        consistent=np.argmax(raw[0])==np.argmax(raw[1][::-1])
        pred='ABCD'[np.argmax(p)]
        out.append(dict(idx=i,category=category,reason=reason,pred=pred,prob=p,
                        exact=pred==category,collapsed=(category in 'AB')==(sum(p[:2])>.5),
                        consistent=bool(consistent)))
    summary={k:sum(r[k] for r in out) for k in ('exact','collapsed','consistent')}
    summary['confusion']=dict(Counter(r['category']+r['pred'] for r in out))
    with (d/'audit.json').open('x') as f:
        json.dump(dict(summary=summary,items=out),f,indent=2)


if __name__=='__main__':
    review(Path(sys.argv[1]))
