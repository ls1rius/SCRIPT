"""Causal frame pointer reuse with a frozen visual calibration set."""
import hashlib
import numpy as np


def score_pool(keys, original, pool, embeddings):
    ids=sorted(pool)
    mat=keys[ids].astype(float)
    sim=(mat@embeddings.T)/np.linalg.norm(mat,axis=1)[:,None]/np.linalg.norm(embeddings,axis=1)
    _,first,inverse=np.unique(mat,axis=0,return_index=True,return_inverse=True)
    sim=sim[first][inverse.reshape(-1)]
    old=sim[[i for i,k in enumerate(ids) if k in original]]
    z=(sim-old.mean(0))/old.std(0).clip(1e-10)
    scores=z[:,0]+z[:,1:].max(1)/2
    assert np.isfinite(scores).all()
    return dict(zip(ids,scores.tolist()))


def rank(scores, original):
    return sorted(scores,key=lambda i:(-scores[i],i not in original,i))


def order_groups(key,stems):
    groups={}
    for uid,text in stems.items():
        stem=' '.join(text.casefold().split())
        digest=hashlib.sha256(f'write1214/{key}/{stem}'.encode()).hexdigest()
        groups.setdefault(digest,[]).append(uid)
    return [sorted(groups[h]) for h in sorted(groups)]


def scan(groups,original,plans,score_fn,policy):
    if policy not in ('A','W'):
        raise ValueError('unknown policy')
    pool=set(original)
    for step,group in enumerate(groups):
        pending=set()
        for uid in group:
            p=plans[uid]
            if p['trigger']:
                selected=p['M']
                scores={}
                decision='fixed_replay'
                add=set(selected) if policy=='A' else {x[0] for x in p['witnesses']}
                assert add<=set(selected)
                pending.update(add-pool)
            else:
                scores=score_fn(uid,frozenset(pool))
                assert set(scores)==pool
                selected=rank(scores,original)[:16]
                decision='read_memory'
                add=set()
            assert len(selected)==len(set(selected))==16
            yield uid,dict(step=step,pool_size=len(pool),decision=decision,scores=scores,
                           selected=selected,prior_hits=sorted(set(selected)&(pool-original)),
                           proposed=sorted(add-pool))
        pool.update(pending)
