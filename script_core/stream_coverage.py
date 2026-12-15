"""Protect a frame list if its displaced visual content has no substitute."""
import numpy as np


def gaps(before, after, ids, vectors, mode):
    if (len(before)!=len(after) or not before or len(set(before))!=len(before)
        or len(set(after))!=len(after) or ids!=sorted(set(before)|set(after))):
        raise ValueError('need distinct frame lists and sorted union')
    if mode=='time':
        t=np.asarray(ids,dtype=float)
        distances=np.abs(t[:,None]-t[None,:])
    elif mode in ('visual','shift'):
        v=np.asarray(vectors,dtype=float)
        if v.ndim!=2 or len(v)!=len(ids) or not np.isfinite(v).all():
            raise ValueError('invalid frame vectors')
        norms=np.linalg.norm(v,axis=1,keepdims=True)
        if not np.all(norms>0):
            raise ValueError('empty feature')
        v=v/norms
        if mode=='shift':
            v=np.roll(v,len(ids)//2,axis=0)
        distances=(1-v@v.T).clip(0,2)
    else:
        raise ValueError('unknown distance')
    def side(a,b):
        trace=[]
        for t in sorted(set(a)-set(b)):
            i=ids.index(t)
            d,j=min((distances[i,ids.index(k)],k) for k in b)
            trace.append([t,j,float(d)])
        return trace,max((x[-1] for x in trace),default=0.)
    old,risk=side(before,after)
    new,benefit=side(after,before)
    return dict(removed=old,added=new,risk=risk,benefit=benefit,veto=risk>=benefit)
