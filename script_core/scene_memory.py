"""Scheme W: online scene memory (coarse entities + relations per scene; targeted re-look at query time).

Online by construction (nothing below uses a later second or the question while the memory is built):
  segmentation  seconds arrive one at a time (EVA-CLIP-8B 1 fps image features, L2-normalized). A new scene
                starts at t when cos(x_t, mean of the open scene) < TAU and the open scene has >= MIN_LEN
                seconds, or when the open scene reaches MAX_LEN seconds (bounds a scene, keeps
                coverage on static video); a last scene shorter than MIN_LEN joins the previous one. TAU is chosen on Dev-300
                features only (no labels): the value whose mean scene count is closest to that of the
                offline DP segmentation (frame-seg K rule) on Dev-300.
  keyframe      medoid of the closed scene (frame_seg.medoid; buffer of that scene only).
  memory        Qwen2.5-VL-7B looks at MEMORY_FRAMES seconds spread over the closed scene and writes
                Summary / Entities / Relations (question-free; one call per scene).
  online uniform  control with bounded storage: keep every second; when more than UNIFORM_CAP are kept,
                double the stride and keep only multiples of it (EgoSchema 180 s -> stride 8, 23 frames).
Query time (question shown; options only to the reader, as always):
  relook        TARGETS scenes with the highest best-second question similarity (archived frame-sim, question
                text only); RELOOK_FRAMES seconds in each; the VLM writes facts visible there that may help the
                question (question only, no options); facts are written back into those scenes' memory.
  control       the same procedure on TARGETS scenes drawn at random (seed from the question id).
  reuse         a later question on the same clip reads the memory with the write-backs of earlier ones.
Gold labels are never read here except in `evaluate`.
"""
import hashlib
import random
import re

import numpy as np

from . import frame_seg as fg
from .frame_clean import paired, helps
from .reader_calibration import argmax

VERSION = 'scheme-W-online-scene-memory-v1'
SECONDS = fg.SECONDS
MIN_LEN = fg.MIN_LEN
MAX_LEN = 30
TAU_GRID = tuple(round(x, 3) for x in np.arange(0.70, 0.995, 0.005))
UNIFORM_CAP = 32
MEMORY_FRAMES = 4
RELOOK_FRAMES = 4
TARGETS = 2
MEMORY_MAX_TOKENS = 192
OBSERVE_MAX_TOKENS = 160
EMPTY_TEXT = 'No information was retained. Evidence is insufficient.'

MEMORY_PROMPT = (
    'These frames come from one scene ({a}s to {b}s) of an egocentric (first-person) video recorded by the '
    'camera wearer, who is called C. Each frame is labeled with its time in seconds.\n'
    'Describe the scene in exactly this format:\n'
    'Summary: <one sentence on what happens in this scene>\n'
    'Entities: <the people, objects and places that are visible, separated by commas>\n'
    'Relations: <up to 5 items "subject | action or relation | object", separated by ";">\n'
    'Describe only what is visible. Do not guess intentions or goals.')
OBSERVE_PROMPT = (
    'These frames come from {a}s to {b}s of an egocentric (first-person) video recorded by the camera wearer, '
    'who is called C. Each frame is labeled with its time in seconds.\n'
    'A question will be asked about the whole video: "{question}"\n'
    'Write up to 5 short lines with facts that are visible in these frames and may help answer it '
    '(people, objects, actions, relations). One fact per line. Describe only what is visible. '
    'If nothing relevant is visible, write "nothing relevant".')

ARMS = ('qonly', 'full', 'qonly+uniform16', 'full+uniform16', 'qonly+online_uniform', 'qonly+key',
        'mem', 'mem+key', 'mem+online_uniform',
        'relook_frames', 'relook', 'control_frames', 'control')
REUSE_ARM = 'reuse'


# ------------------------------------------------------------------ online segmentation

def online_segments(x, tau, min_len=MIN_LEN, max_len=MAX_LEN):
    """x: normalized [T, d]; returns [(start, end)] built left to right; a scene is closed at max_len seconds."""
    bounds, start, total = [], 0, x[0].copy()
    for t in range(1, len(x)):
        mean = total / np.linalg.norm(total)
        if (float(x[t] @ mean) < tau and t - start >= min_len) or t - start >= max_len:
            bounds.append((start, t))
            start, total = t, x[t].copy()
        else:
            total = total + x[t]
    bounds.append((start, len(x)))
    if len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] < min_len:
        last = bounds.pop()
        bounds[-1] = (bounds[-1][0], last[1])
    return bounds


def choose_tau(dev_features, dev_offline_k, grid=TAU_GRID):
    """Label-free: TAU whose mean online scene count on Dev is closest to the offline mean K (ties -> smaller)."""
    target = float(np.mean(dev_offline_k))
    best = None
    for tau in grid:
        mean_k = float(np.mean([len(online_segments(x, tau)) for x in dev_features]))
        if best is None or abs(mean_k - target) < best[2] - 1e-12:
            best = (tau, mean_k, abs(mean_k - target))
    return dict(tau=best[0], dev_mean_k=best[1], dev_offline_mean_k=target)


def boundary_f1(a, b, tol=2):
    """Inner boundaries of two segmentations; a boundary matches one of the other within tol seconds (1-1)."""
    pa, pb = [s for s, _ in a[1:]], [s for s, _ in b[1:]]
    if not pa and not pb:
        return 1.0
    used, hit = set(), 0
    for p in pa:
        cand = [i for i, q in enumerate(pb) if i not in used and abs(p - q) <= tol]
        if cand:
            used.add(min(cand, key=lambda i: abs(pb[i] - p)))
            hit += 1
    prec, rec = hit / max(len(pa), 1), hit / max(len(pb), 1)
    return 0.0 if hit == 0 else 2 * prec * rec / (prec + rec)


def keyframes(x, bounds):
    return [fg.medoid(x, a, b) for a, b in bounds]


def online_uniform(seconds=SECONDS, cap=UNIFORM_CAP):
    kept, stride = [], 1
    for t in range(seconds):
        if t % stride == 0:
            kept.append(t)
        while len(kept) > cap:
            stride *= 2
            kept = [s for s in kept if s % stride == 0]
    return kept


def spread_in(a, b, n):
    """n seconds evenly inside [a, b) (fewer if the scene is shorter)."""
    n = min(n, b - a)
    return sorted({a + int((i + 0.5) * (b - a) / n) for i in range(n)})


def scene_of(bounds, t):
    for i, (a, b) in enumerate(bounds):
        if a <= t < b:
            return i
    raise ValueError(f'second {t} outside the scenes')


# ------------------------------------------------------------------ memory text

def _clean(s):
    return re.sub(r'\s+', ' ', s).strip().strip('"').strip()


def parse_memory(text):
    out = dict(summary='', entities=[], relations=[], parsed=dict(summary=False, entities=False, relations=False))
    for raw in text.splitlines():
        m = re.match(r'^\s*[-*]?\s*\**\s*(summary|entities|relations)\s*\**\s*:\s*(.*)$', raw, re.I)
        if not m:
            continue
        key, body = m.group(1).lower(), m.group(2).strip()
        if key == 'summary':
            out['summary'] = _clean(body)
        elif key == 'entities':
            out['entities'] = [e for e in (_clean(x) for x in body.split(',')) if e]
        else:
            rows = []
            for item in body.split(';'):
                parts = [_clean(p) for p in item.split('|')]
                if any(parts):
                    rows.append(parts if len(parts) == 3 and all(parts) else [_clean(item)])
            out['relations'] = rows
        out['parsed'][key] = bool(out[key])
    return out


def parse_observation(text):
    lines = []
    for raw in text.splitlines():
        s = _clean(re.sub(r'^\s*(?:[-*•]|\d+[.)])\s*', '', raw))
        if s and 'nothing relevant' not in s.lower():
            lines.append(s)
    return lines[:5]


def render_scene(i, bounds, scene, added=()):
    a, b = bounds
    parts = [f'Scene {i + 1} [{a}-{b}s]:']
    if scene['summary']:
        parts.append(scene['summary'].rstrip('.') + '.')
    if scene['entities']:
        parts.append('Entities: ' + ', '.join(scene['entities']) + '.')
    if scene['relations']:
        parts.append('Relations: ' + '; '.join(' '.join(r) for r in scene['relations']) + '.')
    line = ' '.join(parts)
    for fact in added:
        line += f'\n  Re-looked in this scene for an earlier question: {fact.rstrip(".")}.'
    return line


def render_memory(bounds, scenes, added=None):
    added = added or {}
    return '\n'.join(render_scene(i, bounds[i], scenes[i], added.get(i, ())) for i in range(len(bounds)))


def memory_input(question_only_final, text):
    """The archived question-only reader input with the empty-evidence line replaced by the memory text."""
    prompt = question_only_final['prompts'][0]
    if prompt.count(EMPTY_TEXT) != 1:
        raise ValueError('question-only input does not contain the empty-evidence line exactly once')
    out = dict(question_only_final)
    out['prompts'] = [prompt.replace(EMPTY_TEXT, 'Scene memory (written while the video streamed, before the '
                                                 'question):\n' + text)] + list(question_only_final['prompts'][1:])
    return out


def entity_stats(scenes):
    count = {}
    for s in scenes:
        for e in {e.lower() for e in s['entities']}:
            count[e] = count.get(e, 0) + 1
    return count


# ------------------------------------------------------------------ query-time choice

def target_scenes(similarity, bounds, n=TARGETS):
    best = [max(range(a, b), key=lambda t: (round(float(similarity[t]), 12), -t)) for a, b in bounds]
    order = sorted(range(len(bounds)), key=lambda i: (-round(float(similarity[best[i]]), 12), i))
    return sorted(order[:n])


def control_scenes(uid, bounds, n=TARGETS):
    rng = random.Random(int(hashlib.sha256(uid.encode()).hexdigest()[:16], 16))
    return sorted(rng.sample(range(len(bounds)), min(n, len(bounds))))


def relook_seconds(bounds, scenes, keys, per=RELOOK_FRAMES):
    """per scene: `per` seconds spread inside it, avoiding its keyframe when possible."""
    out = {}
    for i in scenes:
        a, b = bounds[i]
        pool = [t for t in range(a, b) if t not in keys]
        pick = spread_in(0, len(pool), per) if pool else []
        out[i] = sorted(pool[j] for j in pick)
    return out


# ------------------------------------------------------------------ evaluation

def comparisons():
    return [
        ('0_online_frames', 'qonly+key', 'qonly+uniform16'),
        ('0_online_frames', 'qonly+online_uniform', 'qonly+uniform16'),
        ('0_online_frames', 'qonly+key', 'qonly+online_uniform'),
        ('1_memory', 'mem', 'qonly'),
        ('1_memory', 'mem', 'full'),
        ('1_memory', 'mem+key', 'qonly+key'),
        ('1_memory', 'mem+online_uniform', 'qonly+online_uniform'),
        ('1_memory', 'mem+key', 'qonly+uniform16'),
        ('1_memory', 'mem+key', 'full+uniform16'),
        ('2_relook', 'relook', 'mem+key'),
        ('2_relook', 'relook', 'control'),
        ('2_relook', 'relook', 'relook_frames'),
        ('2_relook', 'relook_frames', 'control_frames'),
        ('2_relook', 'control', 'mem+key'),
        ('2_relook', 'relook', 'full+uniform16'),
    ]


def margin(values):
    p = sorted(np.exp(values), reverse=True)
    return float(p[0] - p[1])


def selective(scores, ids, base, alt, tau):
    return {u: argmax(scores[u][alt] if margin(scores[u][base]) < tau else scores[u][base]) for u in ids}


def evaluate(scores, gold, dev, rest, repeat=None):
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest)
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in ARMS}
    value = dict(version=VERSION, correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in us)
                                              for g, us in groups.items()} for a in ARMS}, comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    grid = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01)
    sel = {}
    for alt in ('relook', 'control'):
        best = max(grid, key=lambda t: (sum(selective(scores, dev, 'mem+key', alt, t)[u] == int(gold[u])
                                            for u in dev), -t))
        p = selective(scores, ids, 'mem+key', alt, best)
        sel[alt] = dict(threshold_chosen_on_dev=best,
                        relooked={g: sum(margin(scores[u]['mem+key']) < best for u in us) for g, us in groups.items()},
                        vs_mem_key={g: paired(p, pred['mem+key'], us, gold) for g, us in groups.items()})
        sel[alt]['helps_on_rest'] = helps(sel[alt]['vs_mem_key']['rest'])
        sel[alt]['pred'] = p
    sel['relook']['vs_selective_control'] = {g: paired(sel['relook']['pred'], sel['control']['pred'], us, gold)
                                             for g, us in groups.items()}
    for alt in sel:
        sel[alt].pop('pred')
    value['selective_relook'] = sel
    if repeat:
        rp = {u: argmax(scores[u][REUSE_ARM]) for u in repeat}
        value['reuse'] = dict(questions=len(repeat), reuse_vs_mem_key=paired(rp, pred['mem+key'], repeat, gold),
                              reuse_vs_relook=paired(rp, pred['relook'], repeat, gold))
    return value
