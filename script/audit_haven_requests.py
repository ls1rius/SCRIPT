"""Classify rejected planner arguments. Never coerce apparent clip indices into seconds."""
from collections import Counter
from pathlib import Path
import json
import math
import sys
from script.run_haven_paired import checked,read,save,sha


def classify(raw, overview, error):
    try:
        obj=json.loads(raw.strip().removeprefix('```json').removeprefix('```').removesuffix('```'))
    except ValueError:
        return 'non-json'
    if not isinstance(obj,dict):
        return 'non-object'
    gap=obj.get('gap')
    if obj.get('action') in ('inspect','recap') and isinstance(gap,list):
        if len(gap)==2 and all(type(t) in (float,int) and math.isfinite(t) for t in gap):
            return 'array equals global clip span' if gap==overview['span'] else 'other numeric array'
    if error=="'query'":
        return 'missing query'
    if error in ("'start'","'end'"):
        return 'missing boundary'
    if error=='missing gap':
        return 'non-string or missing gap'
    return 'other'


def audit(d):
    cfg=read(d/'design.json')
    base=Path(cfg['parts'])
    src=base/'visual/0'
    side=Path(cfg['score'])
    rows=checked(side,'cases.json',read(side/'seal.json')['cases.json'])
    done=read(src/'done.json')
    assert rows.keys()==done['seals'].keys() and len(rows)==76
    index=Path(read(base/'design.json')['index'])/'0'
    rejected={}
    for u,r in rows.items():
        folder=src/u
        hashes=checked(folder,'seal.json',done['seals'][u])
        if r['stop']!='invalid request':
            continue
        idx=read(index/r['key']/'index.json')
        name=f"step-{r['actions']}.trace.json"
        trace=checked(folder,name,hashes[name])
        assert trace['stop']==r['stop']
        kind=classify(trace['raw'],idx['records'][idx['root']],trace['error'])
        rejected[u]=dict(kind=kind,tag=name,**trace)
    counts=Counter(r['kind'] for r in rejected.values())
    arrays=counts['array equals global clip span']+counts['other numeric array']
    result=dict(invalid=len(rejected),counts=counts,arrays=arrays,
                test=len(rejected)>=19 and arrays>=5,records=rejected)
    save(d/'invalid.json',result)
    print(len(rejected),counts)


if __name__=='__main__':
    audit(Path(sys.argv[1]))
