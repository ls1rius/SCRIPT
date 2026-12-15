"""Closed-block decisions and conservative lexical additions."""
from collections import Counter
import math
import re
import numpy as np

STOP=set('the for and who what where when how why which from does was were are that this with after before first did has have his her they their she its into about behind'.split())


def blocks(keys):
    x=np.asarray(keys,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all() or not len(x):
        raise ValueError('invalid keys')
    norms=np.linalg.norm(x,axis=1)
    if np.any(norms<=0):
        raise ValueError('empty key')
    x=x/norms[:,None]
    score=np.r_[0.,np.clip(1-(x[:-1]*x[1:]).sum(1),0.,2.)]
    for lo in range(0,len(x),8):
        v=score[lo:lo+8]
        yield dict(periodic=lo,change=lo+int(v.argmax()),closed=lo+len(v)-1,
                   eos=len(v)<8,changes=v.tolist())


def terms(text):
    return set(re.findall('[a-z0-9]{3,}',text.lower()))-STOP


def rank(stem,docs,indices,base):
    if len(set(base))!=16 or len(base)!=16 or not set(indices)<=set(docs):
        raise ValueError('bad source set')
    df=Counter(w for v in docs.values() for w in v)
    weights={w:math.log((len(docs)+1)/(df[w]+1)) for w in sorted(terms(stem))}
    match={i:sorted(set(weights)&docs[i]) for i in indices}
    scores={i:sum(weights[w] for w in m) for i,m in match.items()}
    order=sorted(indices,key=lambda i:(-scores[i],i))
    added=[i for i in order if scores[i]>0 and i not in base[:12]][:4]
    frames=base[:12]+added
    fill=[i for i in base[12:] if i not in added][:16-len(frames)]
    return dict(weights=weights,matches=match,scores=scores,order=order,added=added,
                fill=fill,selected=sorted(frames+fill))
