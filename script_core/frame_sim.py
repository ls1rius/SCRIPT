"""Which 16 frames to show: VideoTree-chosen seconds + question-frame similarity (reader layer only).

Same Qwen2.5-VL-7B reader, same letter scoring, same frame size (height 252), same frame note and
same frame count (16) as the frame-probe / frame-clean runs. Only the choice of the 16 seconds changes.

Selections (frames always shown in time order):
  uniform16     the frame-probe uniform 16 (5, 16, ..., 174); scores copied from frame-clean
  vt_uniform16  16 seconds evenly by rank among the seconds the archived VideoTree run selected
  vt_sim16      the 16 VideoTree-selected seconds most similar to the question
  sim16         the 16 seconds (of 0..179) most similar to the question, no VideoTree
Similarity = cosine between the archived EVA-CLIP-8B image feature of each 1 fps frame and the
EVA-CLIP-8B text feature of the question text only (no options). No minimum spacing.
Fallbacks (counted): VideoTree selected < 16 seconds -> vt_uniform16 fills by farthest point,
vt_sim16 fills by similarity from the remaining seconds; no VideoTree selection -> uniform16 / sim16.

Text inputs: qonly (question only) and full (all 180 s LaViLa captions), each with the frames.
Pre-registered primary: vt_sim16 vs uniform16, frames only and full captions; helps = Rest-200
>= 4 more correct and exact McNemar p < .05. Secondary: vt_uniform16 / sim16 vs uniform16,
vt_sim16 vs vt_uniform16 and vs sim16.
"""
from .frame_probe import frame_times, guided_times
from .frame_clean import paired, helps
from .reader_calibration import argmax

VERSION = 'frame-sim-videotree-question-v1'
COUNT = 16
SECONDS = 180
SELECTIONS = ('uniform16', 'vt_uniform16', 'vt_sim16', 'sim16')
NEW = SELECTIONS[1:]
TEXTS = ('qonly', 'full')
ARMS = tuple(f'{t}+{s}' for t in TEXTS for s in SELECTIONS)


def top_by_similarity(similarity, pool, count=COUNT):
    """Highest similarity first; ties -> earlier second."""
    return sorted(pool, key=lambda t: (-similarity[t], t))[:count]


def select(similarity, vt_seconds, count=COUNT, seconds=SECONDS):
    """-> ({selection: sorted seconds}, fallback flags). similarity: list over 0..seconds-1."""
    if len(similarity) != seconds:
        raise ValueError('similarity must cover every second')
    out = dict(uniform16=frame_times(count, seconds),
               sim16=sorted(top_by_similarity(similarity, range(seconds), count)))
    vt = sorted({int(t) for t in vt_seconds or () if 0 <= int(t) < seconds})
    flags = dict(no_videotree=not vt, videotree_short=0 < len(vt) < count, videotree_seconds=len(vt))
    if not vt:
        out['vt_uniform16'], out['vt_sim16'] = out['uniform16'], out['sim16']
    else:
        out['vt_uniform16'] = guided_times(vt, count, seconds)
        chosen = top_by_similarity(similarity, vt, count)
        if len(chosen) < count:
            rest = [t for t in range(seconds) if t not in set(chosen)]
            chosen += top_by_similarity(similarity, rest, count - len(chosen))
        out['vt_sim16'] = sorted(chosen)
    for name, times in out.items():
        if len(times) != count or len(set(times)) != count:
            raise ValueError(f'{name} does not have {count} distinct seconds')
    return out, flags


def spread(times, seconds=SECONDS):
    t = sorted(times)
    gaps = [b - a for a, b in zip(t, t[1:])]
    return dict(span=t[-1] - t[0], min_gap=min(gaps), max_gap=max(gaps + [t[0], seconds - 1 - t[-1]]),
                thirds_covered=len({min(2, x * 3 // seconds) for x in t}))


def comparisons():
    out = []
    for t in TEXTS:
        out.append(('1_primary', f'{t}+vt_sim16', f'{t}+uniform16'))
        for s in ('vt_uniform16', 'sim16'):
            out.append(('2_vs_uniform', f'{t}+{s}', f'{t}+uniform16'))
        out.append(('3_similarity_within_vt', f'{t}+vt_sim16', f'{t}+vt_uniform16'))
        out.append(('3_vt_pool_for_similarity', f'{t}+vt_sim16', f'{t}+sim16'))
    for s in SELECTIONS:
        out.append(('4_captions_with_frames', f'full+{s}', f'qonly+{s}'))
    return out


def evaluate(scores, gold, dev, rest):
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest)
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in ARMS}
    value = dict(version=VERSION, correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in us)
                                              for g, us in groups.items()} for a in ARMS}, comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    return value
