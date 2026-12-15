"""Frame choice, part 3b: scene medoids without filling short videos (complements frame_seg.py).

Same segmentation, K rule and medoid as frame-seg-scene-medoid-cover-v1 (imported, unchanged); same reader,
letter scoring, frame size and note. No question, no options.

Selections (frames shown in time order):
  uniform16       baseline (rescored, anchor shared with frame-seg)
  segK_short      K <= 16: one medoid per segment only (K frames, not filled); K > 16: K = 16, one medoid each
  segK_only       one medoid per segment for every K (K frames: fewer, equal or more than 16)
  uniform_minK16  uniform with min(K, 16) frames (count control for segK_short)
  uniform_K       uniform with K frames (count control for segK_only)

Compared with frame-seg: segK_short vs segK_cover (effect of filling to 16, same frames when K > 16),
segK_only vs segK_all (same idea).
"""
from .frame_probe import frame_times
from .frame_clean import paired, helps
from .reader_calibration import argmax
from . import frame_seg as fg

VERSION = 'frame-seg-no-fill-v1'
SECONDS = fg.SECONDS
BUDGET = fg.BUDGET
SELECTIONS = ('uniform16', 'segK_short', 'segK_only', 'uniform_minK16', 'uniform_K')
TEXTS = ('qonly', 'full')
ARMS = tuple(f'{t}+{s}' for t in TEXTS for s in SELECTIONS)
spread = fg.spread


def select(features, seconds=SECONDS):
    x = fg.normalize(features)
    if len(x) != seconds:
        raise ValueError('features must cover every second')
    totals, bounds = fg.segment_all(x)
    k = fg.choose_k(totals)
    med = lambda bs: sorted(fg.medoid(x, a, b) for a, b in bs)
    out = dict(uniform16=frame_times(BUDGET, seconds),
               segK_short=med(bounds[min(k, BUDGET)]),
               segK_only=med(bounds[k]),
               uniform_minK16=frame_times(min(k, BUDGET), seconds),
               uniform_K=frame_times(k, seconds))
    want = dict(uniform16=BUDGET, segK_short=min(k, BUDGET), segK_only=k, uniform_minK16=min(k, BUDGET), uniform_K=k)
    for name, times in out.items():
        if len(set(times)) != want[name] or len(times) != want[name] or not all(0 <= t < seconds for t in times):
            raise ValueError(f'{name}: bad seconds')
    return out, dict(k=k, bounds_k=bounds[k])


def comparisons():
    out = []
    for t in TEXTS:
        for s in ('segK_short', 'segK_only'):
            out.append(('A_vs_uniform16', f'{t}+{s}', f'{t}+uniform16'))
        out.append(('B_same_count', f'{t}+segK_short', f'{t}+uniform_minK16'))
        out.append(('B_same_count', f'{t}+segK_only', f'{t}+uniform_K'))
        for s in ('uniform_minK16', 'uniform_K'):
            out.append(('B_count_vs_16', f'{t}+{s}', f'{t}+uniform16'))
    for s in SELECTIONS:
        out.append(('D_captions_with_frames', f'full+{s}', f'qonly+{s}'))
    return out


def evaluate(scores, gold, dev, rest, subsets=None):
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest)
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in ARMS}
    value = dict(version=VERSION, correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in us)
                                              for g, us in groups.items()} for a in ARMS}, comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
        for name, us in (subsets or {}).items():
            r[name] = paired(pred[a], pred[b], us, gold)
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    return value
