"""Is a frame that distinguishes a candidate answer being evicted?"""
import numpy as np


def veto(before,after,ids,z,mode):
    if mode not in ('specific','absolute','shift'):
        raise ValueError('unknown comparison')
    if not (len(before)==len(after)==len(set(before))==len(set(after))==16):
        raise ValueError('invalid reader budget')
    if ids!=sorted(set(before)|set(after)):
        raise ValueError('missing or unbound key')
    z=np.asarray(z,float)
    if z.shape!=(len(ids),4) or not np.isfinite(z).all():
        raise ValueError('invalid scores')
    if mode=='shift':
        z=np.roll(z,len(ids)//2,axis=0)
    if mode!='absolute':
        z=np.stack([z[:,i]-np.delete(z,i,axis=1).max(1) for i in range(4)],axis=1)
    def best(seq):
        positions=np.array([ids.index(i) for i in sorted(seq)])
        arg=positions[z[positions].argmax(0)]
        return [ids[j] for j in arg],z[arg,np.arange(4)]
    old,a=best(before)
    new,b=best(after)
    protect=(a>0)&(a-b>=.5)
    if any(protect[j] and old[j] in after for j in range(4)):
        raise AssertionError('retained frame cannot lose peak')
    return dict(before=old,after=new,peaks=a.tolist(),replacement=b.tolist(),
                lost=np.flatnonzero(protect).tolist(),veto=bool(protect.any()))
