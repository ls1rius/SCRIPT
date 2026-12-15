"""Attribute frozen H route changes to scene and local mention scores. No answer inference."""
from pathlib import Path
import sys

import numpy as np

from script.run_haven_paired import read, checked, save
from script_core.qwen_hierarchy import select_views


def variants(clips, plan):
    ranks = plan['ranks']
    f, s, e, h = [np.asarray(ranks[k],dtype=np.float32) for k in ('F','scene','entity','H')]
    if not np.array_equal((f+s+e)/3,h):
        raise ValueError('H does not reproduce from the three archived contributions')
    scores = dict(F=f,scene_only=(f+s+f)/3,entity_only=(f+f+e)/3,H=h)
    candidates = dict(plan['candidates'])
    assert len(candidates)==len(plan['candidates'])
    routes = {k:select_views(clips,v,candidates) for k,v in scores.items()}
    for k in ('F','H'):
        assert routes[k]==plan['routes'][k] and routes[k]['times']==plan[k]
    return {k:r['times'] for k,r in routes.items()}


def audit(root, intervals):
    plans = checked(root,'plan.json',read(root/'prepared.json')['plan'])
    sources = read(root/'seal.json')['streams']
    assert len(plans)==276 and len(sources)==20 and len(intervals)==274
    assert intervals.keys()<=plans.keys()
    rows = {}
    for key,digest in sources.items():
        clips = checked(root/key,'sealed.json',digest)['clips']
        for uid,p in plans.items():
            if p['key']!=key:
                continue
            assert p['source']==digest
            arms = dict(M=p['M'],**variants(clips,p))
            hits = None
            if uid in intervals:
                rec = intervals[uid]
                assert rec['key']==key
                lo,hi = rec['interval']
                hits = {k:any(lo<=t<hi for t in times) for k,times in arms.items()}
            rows[uid] = dict(key=key,frames=arms,hits=hits,
                             scene_changes_H=arms['entity_only']!=arms['H'],
                             entity_changes_H=arms['scene_only']!=arms['H'])
    assert rows.keys()==plans.keys()
    return dict(n=len(rows),annotated=len(intervals),missing=sorted(plans.keys()-intervals.keys()),
                hits={k:sum(rows[u]['hits'][k] for u in intervals) for k in next(iter(rows.values()))['frames']},
                **{k:sum(r[k] for r in rows.values()) for k in ('scene_changes_H','entity_changes_H')},
                rows=rows)


if __name__=='__main__':
    d=Path(sys.argv[1])
    spec=read(d/'design.json')
    save(d/'components.json',audit(Path(spec['root']),read(Path(spec['intervals']))))
