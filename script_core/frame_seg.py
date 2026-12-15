"""Frame choice, part 3: temporal scene segmentation, then frames per scene (no question, no options).

Same reader, letter scoring, frame size (height 252) and frame note as frame-sim; only the seconds change.

Segmentation: archived EVA-CLIP-8B 1 fps image features, L2-normalized. Optimal contiguous K-segmentation
by dynamic programming, cost = sum over segments of squared distance to the segment mean, every segment
>= MIN_LEN seconds. K chosen per video (choose_k): smallest K whose next split lowers the cost by less than
GAIN of the 1-segment cost (fixed from feature statistics of the 500 videos, before any scoring: median K 17,
43% of videos K <= 16, max 28).

Core frame of a segment: medoid (highest mean cosine to the frames of the segment), first / last second
excluded when the segment has >= 5 seconds; ties -> nearer the segment centre, then earlier.

Fill (fewer than the frame budget): greedy farthest point from the frames already chosen with
  d(t, s) = |t - s| / (180 / 16) + (1 - cos(x_t, x_s)) / m,  m = median pairwise (1 - cos) of the video,
min over chosen s; ties -> earlier second.

Selections (frames always shown in time order):
  uniform16           baseline
  seg16_medoid        K = 16 segments, one medoid each
  segK_cover          data K; K <= 16: one medoid per segment + fill to 16; K > 16: same as seg16_medoid
  segK_all            data K; K <= 16: same as segK_cover; K > 16: one medoid per segment (K > 16 frames)
  uniform_matchK      uniform with as many frames as segK_all (count control for segK_all)
  script_scene_cover  SCRIPT/N caption scenes (4-12 per question) as segments, medoid each + fill to 16
"""
import numpy as np

from .frame_probe import frame_times
from .frame_sim import spread
from .frame_clean import paired, helps
from .reader_calibration import argmax

VERSION = 'frame-seg-scene-medoid-cover-v1'
SECONDS = 180
BUDGET = 16
MIN_LEN = 3
MAX_K = 60
GAIN = 0.01
SELECTIONS = ('uniform16', 'seg16_medoid', 'segK_cover', 'segK_all', 'uniform_matchK', 'script_scene_cover')
TEXTS = ('qonly', 'full')
ARMS = tuple(f'{t}+{s}' for t in TEXTS for s in SELECTIONS)


def normalize(features):
    x = np.asarray(features, dtype=np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def segment_costs(x):
    """cost[i, j] = within-segment squared error of seconds i..j-1 (inf if shorter than MIN_LEN)."""
    n = len(x)
    cs = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, axis=0)])
    sq = np.concatenate([[0.0], np.cumsum((x * x).sum(1))])
    cost = np.full((n + 1, n + 1), np.inf)
    for i in range(n):
        j = np.arange(i + MIN_LEN, n + 1)
        if len(j):
            s = cs[j] - cs[i]
            cost[i, j] = sq[j] - sq[i] - (s * s).sum(1) / (j - i)
    return cost


def segment_all(x, max_k=MAX_K):
    """Optimal segmentations for K = 1..max_k. -> (totals[K], bounds[K] = list of (start, end))."""
    n = len(x)
    cost = segment_costs(x)
    max_k = min(max_k, n // MIN_LEN)
    best = np.full((max_k + 1, n + 1), np.inf)
    arg = np.zeros((max_k + 1, n + 1), dtype=int)
    best[0, 0] = 0.0
    for k in range(1, max_k + 1):
        cand = best[k - 1][:, None] + cost             # [i, j]
        arg[k] = np.argmin(cand, axis=0)
        best[k] = cand[arg[k], np.arange(n + 1)]
    totals, bounds = {}, {}
    for k in range(1, max_k + 1):
        if not np.isfinite(best[k, n]):
            continue
        cuts, j = [], n
        for kk in range(k, 0, -1):
            i = arg[kk, j]
            cuts.append((int(i), int(j)))
            j = i
        totals[k], bounds[k] = float(best[k, n]), cuts[::-1]
    return totals, bounds


def choose_k(totals, gain=GAIN):
    base = totals[1]
    ks = sorted(totals)
    for k in ks:
        nxt = totals.get(k + 1)
        if nxt is None or totals[k] - nxt < gain * base:
            return k
    return ks[-1]


def medoid(x, start, end):
    idx = list(range(start + 1, end - 1)) if end - start >= 5 else list(range(start, end))
    seg = x[start:end]
    score = (x[idx] @ seg.T).mean(1)
    centre = (start + end - 1) / 2
    return min(zip(idx, score), key=lambda p: (-round(float(p[1]), 12), abs(p[0] - centre), p[0]))[0]


def fill(x, chosen, budget=BUDGET):
    n = len(x)
    if len(chosen) >= budget:
        return sorted(chosen)
    sims = x @ x.T
    iu = np.triu_indices(n, 1)
    m = float(np.median(1 - sims[iu])) or 1.0
    t = np.arange(n)
    chosen = list(chosen)
    dist = np.full(n, np.inf)
    for s in chosen:
        dist = np.minimum(dist, np.abs(t - s) / (SECONDS / BUDGET) + (1 - sims[s]) / m)
    while len(chosen) < budget:
        dist[chosen] = -np.inf
        s = int(np.argmax(dist))              # first max -> earlier second
        chosen.append(s)
        dist = np.minimum(dist, np.abs(t - s) / (SECONDS / BUDGET) + (1 - sims[s]) / m)
    return sorted(chosen)


def merge_to(x, bounds, k):
    """Merge adjacent segments with the most similar means until k remain (for scene lists > k)."""
    bounds = list(bounds)
    while len(bounds) > k:
        means = [x[a:b].mean(0) for a, b in bounds]
        sims = [float(means[i] @ means[i + 1] / np.linalg.norm(means[i]) / np.linalg.norm(means[i + 1]))
                for i in range(len(bounds) - 1)]
        i = int(np.argmax(sims))
        bounds[i:i + 2] = [(bounds[i][0], bounds[i + 1][1])]
    return bounds


def select(features, script_scenes, seconds=SECONDS):
    x = normalize(features)
    if len(x) != seconds:
        raise ValueError('features must cover every second')
    totals, bounds = segment_all(x)
    k = choose_k(totals)
    med = lambda bs: [medoid(x, a, b) for a, b in bs]
    out = dict(uniform16=frame_times(BUDGET, seconds), seg16_medoid=sorted(med(bounds[BUDGET])))
    if k <= BUDGET:
        out['segK_cover'] = fill(x, med(bounds[k]))
        out['segK_all'] = out['segK_cover']
    else:
        out['segK_cover'] = out['seg16_medoid']
        out['segK_all'] = sorted(med(bounds[k]))
    out['uniform_matchK'] = frame_times(len(out['segK_all']), seconds)
    sb = [(int(a), int(b)) for a, b in script_scenes]
    if sb[0][0] != 0 or sb[-1][1] != seconds or any(p[1] != q[0] for p, q in zip(sb, sb[1:])):
        raise ValueError('SCRIPT scenes must tile the clip')
    if len(sb) > BUDGET:
        sb = merge_to(x, sb, BUDGET)
    out['script_scene_cover'] = fill(x, med(sb))
    for name, times in out.items():
        if len(set(times)) != len(times) or times != sorted(times) or not all(0 <= t < seconds for t in times):
            raise ValueError(f'{name}: bad seconds')
        if name not in ('segK_all', 'uniform_matchK') and len(times) != BUDGET:
            raise ValueError(f'{name} does not have {BUDGET} frames')
    info = dict(k=k, bounds_k=bounds[k], bounds_16=bounds[BUDGET], script_scenes=len(script_scenes),
                uniform16_scenes_hit=len({i for t in out['uniform16'] for i, (a, b) in enumerate(bounds[k])
                                          if a <= t < b}),
                cost_ratio_k=totals[k] / totals[1])
    return out, info


def comparisons():
    out = []
    for t in TEXTS:
        for s in ('seg16_medoid', 'segK_cover', 'segK_all', 'script_scene_cover'):
            out.append(('A_vs_uniform16', f'{t}+{s}', f'{t}+uniform16'))
        out.append(('B_more_frames_same_count', f'{t}+segK_all', f'{t}+uniform_matchK'))
        out.append(('B_more_frames_vs_16', f'{t}+uniform_matchK', f'{t}+uniform16'))
        out.append(('C_visual_vs_script_scenes', f'{t}+segK_cover', f'{t}+script_scene_cover'))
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
