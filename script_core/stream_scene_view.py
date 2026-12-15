"""Reconstruct a snapshot at an observed 30-second clip frontier.

The caller must advance closed_count only when the last clip is sealed. For a
partial final clip this requires the actual end-of-stream signal. Unscored
clips are returned individually rather than linked to an earlier scene.
"""
from script_core.stream_scene_score import mentions


def snapshot(key, segments, windows, closed_count):
    if type(closed_count) is not int or not 0 <= closed_count <= len(segments):
        raise ValueError('unknown frontier')
    visible=[]
    for i in range(closed_count):
        r=segments[i]
        if r['index']!=i or r['available_after_segment']<i:
            raise ValueError('invalid order')
        if r['available_after_segment']>=closed_count:
            break
        if any(f['ms']//30000!=i for f in r['frames']):
            raise ValueError('source outside clip')
        visible.append(r)
    limit=0
    cuts=[]
    for record in windows:
        lo,hi=record['span']
        if hi>len(visible):
            break
        if hi<=limit or lo!=max(0,limit-3):
            raise ValueError('window order')
        limit=hi
        cuts=record['cuts']
        if not cuts or cuts[0]!=0 or cuts!=sorted(set(cuts)) or cuts[-1]>=limit:
            raise ValueError('invalid scene starts')
    starts=cuts+list(range(limit,len(visible)))
    scenes=[]
    for lo,hi in zip(starts,starts[1:]+[len(visible)]):
        block=visible[lo:hi]
        scenes.append(dict(span=[lo,hi],grouped=hi<=limit,
                           sources=[(r['call'],r['row']) for r in block],
                           mentions=[m for r in block for m in mentions(key,r)]))
    return dict(closed=closed_count,available=len(visible),scored=limit,scenes=scenes)


def stable_trace(windows):
    """Freeze both positive and negative boundary decisions through each seam."""
    last = 0
    cuts = []
    stable = []
    for window in windows:
        lo, hi = window['span']
        if lo != max(0, last-3) or hi <= last:
            raise ValueError('window order')
        frozen = [i for i in cuts if i <= lo] or [0]
        scores = {int(i): sum(x)/2 for i, x in window['signed'].items()}
        if set(scores) != set(range(lo+1, hi)):
            raise ValueError('incomplete window')
        need = (hi+3)//4 - len(frozen)
        if not 0 <= need <= len(scores):
            raise ValueError('infeasible quota')
        cuts = frozen + sorted(sorted(scores, key=lambda i: (-scores[i], i))[:need])
        stable.append(dict(span=[lo, hi], cuts=cuts))
        last = hi
    return stable
