"""Frame choice, part 3c: scenes cut on LaViLa captions instead of image features (complements frame_seg.py).

Only the segmentation input changes. Per-second LaViLa caption (leading #tag removed) -> EVA-CLIP-8B text
feature, L2-normalized; then the same DP K-segmentation (frame_seg.segment_all, MIN_LEN 3) and the same K
rule (frame_seg.choose_k, gain fixed in GAIN below before any scoring). Core frame (medoid) and fill are
unchanged and still use the archived EVA-CLIP-8B image features, inside the caption-defined segments.
Same reader, letter scoring, frame size and note. No question, no options.

Selections (frames shown in time order):
  uniform16       baseline
  seg16_medoid    K = 16 caption segments, one image medoid each
  segK_cover      K <= 16: medoid per segment + fill to 16; K > 16: same as seg16_medoid
  segK_all        K <= 16: same as segK_cover; K > 16: medoid per segment (K frames)
  segK_short      K <= 16: medoid per segment, no fill; K > 16: same as seg16_medoid
  segK_only       medoid per segment for every K (K frames)
  uniform_matchK  uniform, as many frames as segK_all  (= max(K, 16))
  uniform_minK16  uniform, as many frames as segK_short (= min(K, 16))
  uniform_K       uniform, as many frames as segK_only  (= K)
"""
import numpy as np

from .frame_probe import frame_times
from .frame_clean import paired, helps
from .reader_calibration import argmax
from . import frame_seg as fg

VERSION = 'frame-seg-lavila-text-v1'
SECONDS = fg.SECONDS
BUDGET = fg.BUDGET
GAIN = fg.GAIN
SELECTIONS = ('uniform16', 'seg16_medoid', 'segK_cover', 'segK_all', 'segK_short', 'segK_only',
              'uniform_matchK', 'uniform_minK16', 'uniform_K')
SEG = ('seg16_medoid', 'segK_cover', 'segK_all', 'segK_short', 'segK_only')
TEXTS = ('qonly', 'full')
ARMS = tuple(f'{t}+{s}' for t in TEXTS for s in SELECTIONS)


def spread(times, seconds=SECONDS):
    """frame_sim.spread, also defined for a single frame (K = 1: min_gap 0)."""
    t = sorted(times)
    if len(t) > 1:
        return fg.spread(t, seconds)
    return dict(span=0, min_gap=0, max_gap=max(t[0], seconds - 1 - t[0]), thirds_covered=1)


def select(image_features, text_features, gain=GAIN, seconds=SECONDS):
    x, z = fg.normalize(image_features), fg.normalize(text_features)
    if len(x) != seconds or len(z) != seconds:
        raise ValueError('features must cover every second')
    totals, bounds = fg.segment_all(z)
    k = fg.choose_k(totals, gain)
    med = lambda bs: sorted(fg.medoid(x, a, b) for a, b in bs)
    out = dict(uniform16=frame_times(BUDGET, seconds), seg16_medoid=med(bounds[BUDGET]))
    if k <= BUDGET:
        out['segK_cover'] = fg.fill(x, med(bounds[k]))
        out['segK_all'] = out['segK_cover']
        out['segK_short'] = med(bounds[k])
    else:
        out['segK_cover'] = out['segK_short'] = out['seg16_medoid']
        out['segK_all'] = med(bounds[k])
    out['segK_only'] = med(bounds[k])
    out['uniform_matchK'] = frame_times(len(out['segK_all']), seconds)
    out['uniform_minK16'] = frame_times(len(out['segK_short']), seconds)
    out['uniform_K'] = frame_times(k, seconds)
    want = dict(uniform16=BUDGET, seg16_medoid=BUDGET, segK_cover=BUDGET, segK_all=max(k, BUDGET),
                segK_short=min(k, BUDGET), segK_only=k, uniform_matchK=max(k, BUDGET),
                uniform_minK16=min(k, BUDGET), uniform_K=k)
    for name, times in out.items():
        if len(times) != want[name] or len(set(times)) != len(times) or times != sorted(times) \
                or not all(0 <= t < seconds for t in times):
            raise ValueError(f'{name}: bad seconds')
    lengths = [b - a for a, b in bounds[BUDGET]]
    info = dict(k=k, bounds_k=bounds[k], bounds_16=bounds[BUDGET], cost_ratio_k=totals[k] / totals[1],
                short_segments_16=sum(n <= 5 for n in lengths),
                max_gap={s: max((b - a for a, b in zip(out[s], out[s][1:])), default=seconds) for s in SEG})
    return out, info


def comparisons():
    out = []
    for t in TEXTS:
        for s in SEG:
            out.append(('A_vs_uniform16', f'{t}+{s}', f'{t}+uniform16'))
        for s, u in (('segK_all', 'uniform_matchK'), ('segK_short', 'uniform_minK16'), ('segK_only', 'uniform_K')):
            out.append(('B_same_count', f'{t}+{s}', f'{t}+{u}'))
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
