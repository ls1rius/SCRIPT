"""One-step temporal routing on a closed stream prefix."""
import re
import numpy as np

ARMS=('direct','reverse','either','offset','whole')
MARKER=re.compile(r'\b(before|after)\b',re.I)


def clause(text):
    hits=list(MARKER.finditer(text))
    if len(hits)!=1:
        return {'reject':'marker count','count':len(hits)}
    hit=hits[0]
    target=text[:hit.start()].strip()
    anchor=text[hit.end():].strip(' ?.,!')
    if not target:
        anchor,sep,target=anchor.partition(',')
        if not sep:
            return {'reject':'no leading separator'}
    anchor,target=[x.strip(' ?.,!') for x in (anchor,target)]
    if not anchor or not target:
        return {'reject':'empty component'}
    return dict(anchor=anchor,target=target,marker=hit.group().lower())


def choose(ms,global_score,anchor_score,marker,arm):
    if marker not in ('before','after') or arm not in ARMS:
        raise ValueError('unknown policy or direction')
    times=np.asarray(ms,dtype=np.int64)
    n=len(times)
    if n<16 or times.ndim!=1 or times[0]<0 or not np.all(np.diff(times)>0):
        raise ValueError('expected distinct ordered observations')
    def ranking(values):
        x=np.asarray(values,dtype=float)
        if x.shape!=(n,) or not np.isfinite(x).all():
            raise ValueError('invalid score trace')
        return np.argsort(-x,kind='stable').tolist()
    base=ranking(global_score)
    peaks=[]
    for i in ranking(anchor_score):
        if all(abs(times[i]-times[j])>=60000 for j in peaks):
            peaks.append(i)
            if len(peaks)==4:
                break
    direction=(1 if marker=='after' else -1)*(-1 if arm=='reverse' else 1)
    used=set(base[:8]+peaks)
    trace=[]
    for i in peaks:
        delta=(times-times[i])*direction
        distance=np.abs(delta) if arm=='either' else delta
        candidates=np.flatnonzero((distance>=1000)&(distance<=90000)).tolist()
        if arm=='offset':
            candidates.sort(key=lambda j:(abs(distance[j]-16000),j))
        else:
            candidates.sort(key=lambda j:(-global_score[j],j))
        picked=next((j for j in candidates if j not in used),None)
        if picked is not None:
            used.add(picked)
        trace.append(dict(peak=i,ordered=candidates,picked=picked))
    fill=[]
    for i in base:
        if len(used)==16:
            break
        if i not in used:
            fill.append(i)
            used.add(i)
    return dict(core=base[:8],peaks=peaks,links=trace,fill=fill,selected=sorted(used),
                stop='single 16-frame read')
