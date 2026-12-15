"""Answer-independent historical support scores. No benchmark metadata here."""
from fractions import Fraction
import numpy as np


def prefix_indices(times, cut):
    """Exact local presentation times. Never include a frame at the cut."""
    if not isinstance(cut,Fraction) or cut<=0:
        raise ValueError('invalid query clock')
    end=0
    for i,t in enumerate(times):
        if not isinstance(t,Fraction) or t<0 or (i and times[i-1]>=t):
            raise ValueError('invalid presentation timestamp')
        if t>=cut:
            break
        end+=1
    if not end:
        raise ValueError('no visible source')
    return end


def support(scores):
    scores=np.asarray(scores,dtype=np.float64)
    if scores.ndim!=1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError('invalid observations')
    sparse=4*int(np.argmax(scores[::4]))
    peak=int(np.argmax(scores))
    pairs=np.minimum(scores[:-1],scores[1:]) if len(scores)>1 else scores
    i=int(pairs.argmax())
    evidence=[i,i+1] if len(scores)>1 else [i]
    missing=bool(pairs[i]>scores[sparse])
    return dict(scores=dict(pair=float(pairs[i]),sparse=float(scores[sparse]),
                            peak=float(scores[peak]),average=float(scores.mean())),
                sparse_id=sparse,peak_id=peak,evidence=evidence,missing=missing,
                additional=[j for j in evidence if j%4] if missing else [],
                reason='adjacent support above sparse maximum' if missing else 'no stronger pair')


def route(times, image_keys, question_key, cut):
    n=prefix_indices(times,cut)
    if n>len(image_keys):
        raise ValueError('missing image keys')
    matrix=np.asarray(image_keys[:n],dtype=float)
    query=np.asarray(question_key,dtype=float)
    if matrix.ndim!=2 or matrix.shape[1:]!=query.shape:
        raise ValueError('incompatible keys')
    sims=(matrix@query)/np.linalg.norm(matrix,axis=1)/np.linalg.norm(query)
    return dict(n=n, similarities=sims.tolist(),full=support(sims),first8=support(sims[:8]))
