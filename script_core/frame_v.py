"""Scheme V: scene segmentation with an unlimited frame count (one frame per scene), and three improvements.

Base V (= frame-seg-qbest segK_qall): the frame-seg segmentation (EVA-CLIP-8B 1 fps image features, optimal
contiguous DP segmentation, data-chosen K, every segment >= 3 s); one question-best second per segment
(frame_seg_q.question_best); K < 16 -> farthest-point fill to 16 (no question); K > 16 -> K frames, no merging.
Reader, letter scoring, frame size (height 252) and frame note are those of frame-sim / frame-seg.

Similarity (per second): cosine of the EVA-CLIP-8B image feature and an EVA-CLIP-8B text feature.
  q        question text only (archived frame-sim similarity)
  qo_cat   question + all five options in one text ("<question> Options: <o1>; <o2>; ...")
  qo_max   max over the five texts "<question> <option i>"
Gold labels are never read here.

Selections (frames shown in time order):
  uniform16                     anchor (agreement with frame-clean reported)
  1. Fewer frames (N = 4, 8) - does segmentation help when uniform frames miss scenes?
  uniformN                      uniform N
  segN_medoid                   DP with exactly N segments, medoid each
  segN_qbest                    DP with exactly N segments, question-best each
  vrankN                        data-K scenes; K <= N: question-best each + fill to N;
                                K > N: the N scenes with the highest best-second similarity, question-best each
  2. More frames where the question points (V + 8)
  v                             base V (rescored; agreement with frame-seg-qbest segK_qall reported)
  v_rel8                        V + 8 seconds, greedy by question similarity, >= 2 s from every chosen second,
                                at most 2 ADDED per scene (raised only when the scenes are too few; reported)
  v_far8                        V + 8 seconds by the frame-seg farthest-point fill (no question)
  uniform_v8                    uniform with as many frames as v_rel8
  3. Better relevance signal (same segments and fill as V)
  v_qo_cat                      V with the qo_cat similarity
  v_qo_max                      V with the qo_max similarity
"""
import numpy as np

from .frame_probe import frame_times
from .frame_clean import paired, helps
from .reader_calibration import argmax
from . import frame_seg as fg
from . import frame_seg_q as fq

VERSION = 'scheme-V-unlimited-scene-frames-v1'
SECONDS = fg.SECONDS
BUDGET = fg.BUDGET
SMALL = (4, 8)
EXTRA = 8
MIN_SPACING = 2
SCENE_CAP = 2
SELECTIONS = ('uniform16',
              'uniform4', 'seg4_medoid', 'seg4_qbest', 'vrank4',
              'uniform8', 'seg8_medoid', 'seg8_qbest', 'vrank8',
              'v', 'v_rel8', 'v_far8', 'uniform_v8',
              'v_qo_cat', 'v_qo_max')
TEXTS = ('qonly', 'full')
ARMS = tuple(f'{t}+{s}' for t in TEXTS for s in SELECTIONS)
spread = fg.spread


def scene_of(bounds, t):
    for i, (a, b) in enumerate(bounds):
        if a <= t < b:
            return i
    raise ValueError(f'second {t} outside the segments')


def base_v(x, similarity, bounds_k):
    """Question-best per scene; fewer than 16 -> farthest-point fill to 16; more -> all of them."""
    best = [fq.question_best(similarity, a, b) for a, b in bounds_k]
    return fg.fill(x, best) if len(bounds_k) <= BUDGET else sorted(best)


def ranked_scenes(x, similarity, bounds_k, n):
    best = [fq.question_best(similarity, a, b) for a, b in bounds_k]
    if len(best) <= n:
        return fg.fill(x, best, budget=n)
    order = sorted(range(len(best)), key=lambda i: (-round(float(similarity[best[i]]), 12), i))[:n]
    return sorted(best[i] for i in order)


def add_relevant(similarity, bounds_k, chosen, extra=EXTRA, spacing=MIN_SPACING, cap=SCENE_CAP):
    """-> (seconds, cap actually used). cap limits the ADDED seconds per scene; raised by 1 only if the
    scenes cannot take `extra` seconds otherwise (few scenes), and the raise is reported."""
    chosen = sorted(chosen)
    order = sorted(range(len(similarity)), key=lambda t: (-round(float(similarity[t]), 12), t))
    while True:
        per_scene = [0] * len(bounds_k)
        added = []
        for t in order:
            if len(added) == extra:
                break
            if any(abs(t - c) < spacing for c in chosen + added):
                continue
            s = scene_of(bounds_k, t)
            if per_scene[s] >= cap:
                continue
            per_scene[s] += 1
            added.append(t)
        if len(added) == extra:
            return sorted(chosen + added), cap
        if cap >= extra:
            raise ValueError('could not add enough relevant seconds')
        cap += 1


def option_similarity(features, text_rows, kind):
    """features: normalized [180, d]; text_rows: normalized [m, d] -> per-second similarity."""
    s = features @ np.asarray(text_rows, dtype=np.float64).T
    if kind == 'qo_cat':
        if s.shape[1] != 1:
            raise ValueError('qo_cat expects one text')
        return s[:, 0]
    if kind == 'qo_max':
        return s.max(1)
    raise ValueError(kind)


def select(features, similarity, qo_cat, qo_max, seconds=SECONDS):
    """features: raw 1 fps image features; similarity / qo_cat / qo_max: per-second scores."""
    x = fg.normalize(features)
    for s in (similarity, qo_cat, qo_max):
        if len(s) != seconds:
            raise ValueError('every similarity must cover every second')
    if len(x) != seconds:
        raise ValueError('features must cover every second')
    totals, bounds = fg.segment_all(x)
    k = fg.choose_k(totals)
    bk = bounds[k]
    out = dict(uniform16=frame_times(BUDGET, seconds))
    for n in SMALL:
        out[f'uniform{n}'] = frame_times(n, seconds)
        out[f'seg{n}_medoid'] = sorted(fg.medoid(x, a, b) for a, b in bounds[n])
        out[f'seg{n}_qbest'] = sorted(fq.question_best(similarity, a, b) for a, b in bounds[n])
        out[f'vrank{n}'] = ranked_scenes(x, similarity, bk, n)
    out['v'] = base_v(x, similarity, bk)
    out['v_rel8'], cap_used = add_relevant(similarity, bk, out['v'])
    out['v_far8'] = fg.fill(x, out['v'], budget=len(out['v']) + EXTRA)
    out['uniform_v8'] = frame_times(len(out['v_rel8']), seconds)
    out['v_qo_cat'] = base_v(x, qo_cat, bk)
    out['v_qo_max'] = base_v(x, qo_max, bk)
    want = {f'uniform{n}': n for n in SMALL}
    want.update({f'seg{n}_{m}': n for n in SMALL for m in ('medoid', 'qbest')})
    want.update({f'vrank{n}': n for n in SMALL}, uniform16=BUDGET)
    nv = max(k, BUDGET)
    want.update(v=nv, v_rel8=nv + EXTRA, v_far8=nv + EXTRA, uniform_v8=nv + EXTRA, v_qo_cat=nv, v_qo_max=nv)
    for name, times in out.items():
        if len(times) != want[name] or len(set(times)) != len(times) or times != sorted(times) \
                or not all(0 <= t < seconds for t in times):
            raise ValueError(f'{name}: bad seconds')
    return out, dict(k=k, bounds_k=bk, bounds_16=bounds[BUDGET], bounds_4=bounds[4], bounds_8=bounds[8],
                    rel8_scene_cap_used=cap_used)


def comparisons():
    out = []
    for t in TEXTS:
        for n in SMALL:
            for s in (f'seg{n}_medoid', f'seg{n}_qbest', f'vrank{n}'):
                out.append((f'1_fewer_frames_{n}', f'{t}+{s}', f'{t}+uniform{n}'))
            out.append((f'1_fewer_frames_{n}', f'{t}+vrank{n}', f'{t}+seg{n}_qbest'))
        out.append(('2_extra_frames', f'{t}+v_rel8', f'{t}+v_far8'))
        out.append(('2_extra_frames', f'{t}+v_rel8', f'{t}+uniform_v8'))
        out.append(('2_extra_frames', f'{t}+v_rel8', f'{t}+v'))
        out.append(('2_extra_frames', f'{t}+v_far8', f'{t}+v'))
        for s in ('v_qo_cat', 'v_qo_max'):
            out.append(('3_relevance_signal', f'{t}+{s}', f'{t}+v'))
            out.append(('3_relevance_signal', f'{t}+{s}', f'{t}+uniform16'))
        out.append(('0_base_v', f'{t}+v', f'{t}+uniform16'))
    for s in SELECTIONS:
        out.append(('4_captions_with_frames', f'full+{s}', f'qonly+{s}'))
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
