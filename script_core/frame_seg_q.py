"""Frame choice, part 3c: scene segmentation, then the most question-similar second of each scene.

Single change from frame-seg-scene-medoid-cover-v1: the core frame of a segment is the second with the highest
question similarity instead of the medoid. Everything else is imported unchanged from frame_seg: segmentation,
K rule, candidate seconds of a segment (first / last second excluded when the segment has >= 5 seconds), the
farthest-point fill (time + visual distance, no question), reader, letter scoring, frame size and note.

Question similarity: the archived frame-sim similarity (cosine of EVA-CLIP-8B 1 fps image feature and the
EVA-CLIP-8B text feature of the question only, no options). Ties -> nearer the segment centre, then earlier.

Selections (frames shown in time order):
  uniform16     baseline (rescored, anchor shared with frame-seg)
  seg16_qbest   K = 16 segments, one question-best second each               (frame-seg: seg16_medoid)
  segK_qcover   data K; K <= 16: question-best per segment + fill to 16; K > 16: same as seg16_qbest
                                                                               (frame-seg: segK_cover)
  segK_qall     data K; K <= 16: same as segK_qcover; K > 16: question-best per segment (K frames)
                                                                               (frame-seg: segK_all)
"""
from .frame_probe import frame_times
from .frame_clean import paired, helps
from .reader_calibration import argmax
from . import frame_seg as fg

VERSION = 'frame-seg-question-best-per-scene-v1'
SECONDS = fg.SECONDS
BUDGET = fg.BUDGET
SELECTIONS = ('uniform16', 'seg16_qbest', 'segK_qcover', 'segK_qall')
TEXTS = ('qonly', 'full')
ARMS = tuple(f'{t}+{s}' for t in TEXTS for s in SELECTIONS)
spread = fg.spread
# counterpart in frame-seg (same segments and fill, medoid instead of question-best)
MEDOID_TWIN = dict(seg16_qbest='seg16_medoid', segK_qcover='segK_cover', segK_qall='segK_all')


def candidates(start, end):
    """Same candidate seconds as frame_seg.medoid."""
    return list(range(start + 1, end - 1)) if end - start >= 5 else list(range(start, end))


def question_best(similarity, start, end):
    centre = (start + end - 1) / 2
    return min(candidates(start, end),
               key=lambda t: (-round(float(similarity[t]), 12), abs(t - centre), t))


def select(features, similarity, seconds=SECONDS):
    x = fg.normalize(features)
    if len(x) != seconds or len(similarity) != seconds:
        raise ValueError('features and similarity must cover every second')
    totals, bounds = fg.segment_all(x)
    k = fg.choose_k(totals)
    best = lambda bs: [question_best(similarity, a, b) for a, b in bs]
    out = dict(uniform16=frame_times(BUDGET, seconds), seg16_qbest=sorted(best(bounds[BUDGET])))
    if k <= BUDGET:
        out['segK_qcover'] = fg.fill(x, best(bounds[k]))
        out['segK_qall'] = out['segK_qcover']
    else:
        out['segK_qcover'] = out['seg16_qbest']
        out['segK_qall'] = sorted(best(bounds[k]))
    for name, times in out.items():
        want = max(k, BUDGET) if name == 'segK_qall' else BUDGET
        if len(times) != want or len(set(times)) != want or times != sorted(times) \
                or not all(0 <= t < seconds for t in times):
            raise ValueError(f'{name}: bad seconds')
    return out, dict(k=k, bounds_k=bounds[k], bounds_16=bounds[BUDGET])


def comparisons():
    out = []
    for t in TEXTS:
        for s in SELECTIONS[1:]:
            out.append(('A_vs_uniform16', f'{t}+{s}', f'{t}+uniform16'))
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
