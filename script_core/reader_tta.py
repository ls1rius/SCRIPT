"""Reader-side probe: how the 7B reader looks at the same evidence (frames / option order), not what evidence.

Same Qwen2.5-VL-7B reader, letter scoring, frame note and text inputs as frame-clean / frame-seg. Text inputs:
qonly (question only) and full (all 180 s LaViLa captions), each with frames.

Forward passes per question and text (9):
  u16_h252        uniform 16 frames (5, 16, ..., 174), height 252: the anchor (= frame-clean qonly+F / full+F)
  u16_h364        same 16 seconds at height 364 (source frames are 360 high: about native resolution)
  u8_h364         uniform 8 seconds at height 364 (about the same image tokens as u16_h252)
  u16_h252_pm4    uniform 16 shifted by -4 s (1, 12, ..., 170)
  u16_h252_pp4    uniform 16 shifted by +4 s (9, 20, ..., 178)
  u16_h252_r1..r4 anchor frames, options rotated cyclically by k (letter i shows original option (i+k) mod 5);
                  scores are mapped back to the original options before anything else

Derived (CPU, in evaluate): mean of renormalized letter probabilities over
  ens_phase3   anchor + the two shifted phases (48 distinct seconds seen, each pass still 16 uniform frames)
  ens_perm5    anchor + r1..r4 (each original option appears once at every letter)
  ens_all7     the seven passes above

Primary (pre-registered): each of u16_h364, u8_h364, ens_phase3, ens_perm5, ens_all7 vs u16_h252, same text.
helps = Rest-200 >= 4 more correct and exact McNemar p < .05. 10 primary comparisons, not corrected.
"""
import math
import re

from .frame_probe import frame_times, FRAME_COUNT, CLIP_SECONDS
from .frame_clean import paired, helps
from .reader_calibration import argmax, renormalize

VERSION = 'reader-tta-resolution-phase-option-order-v1'
TEXTS = ('qonly', 'full')
HEIGHTS = dict(h252=252, h364=364)
SHIFT = 4
ROTATIONS = (1, 2, 3, 4)
PASSES = ('u16_h252', 'u16_h364', 'u8_h364', 'u16_h252_pm4', 'u16_h252_pp4') + tuple(f'u16_h252_r{k}' for k in ROTATIONS)
ENSEMBLES = dict(ens_phase3=('u16_h252', 'u16_h252_pm4', 'u16_h252_pp4'),
                 ens_perm5=('u16_h252',) + tuple(f'u16_h252_r{k}' for k in ROTATIONS),
                 ens_all7=('u16_h252', 'u16_h252_pm4', 'u16_h252_pp4') + tuple(f'u16_h252_r{k}' for k in ROTATIONS))
NEW = ('u16_h364', 'u8_h364') + tuple(ENSEMBLES)
SCORED_ARMS = tuple(f'{t}+{p}' for t in TEXTS for p in PASSES)
ARMS = tuple(f'{t}+{p}' for t in TEXTS for p in ('u16_h252',) + NEW)
LETTERS = 'ABCDE'
OPTION_LINE = re.compile(r'^ ([A-E]): (.*)$')


def frame_sets(seconds=CLIP_SECONDS):
    u16 = frame_times(FRAME_COUNT, seconds)
    clip = lambda ts: [min(seconds - 1, max(0, t)) for t in ts]
    return dict(u16=u16, u8=frame_times(8, seconds), pm4=clip([t - SHIFT for t in u16]),
                pp4=clip([t + SHIFT for t in u16]))


def frame_size(width, height, target):
    w = max(28, round(width * target / height / 28) * 28)
    return w, target


def pass_frames(name):
    """-> (frame set key, height) for a scored pass."""
    if name.startswith('u8'):
        return 'u8', 364
    if name.endswith('_pm4'):
        return 'pm4', 252
    if name.endswith('_pp4'):
        return 'pp4', 252
    return 'u16', 364 if '_h364' in name else 252


def rotation(name):
    m = re.search(r'_r(\d)$', name)
    return int(m.group(1)) if m else 0


def rotate_prompt(prompt, k):
    """Rotate the five option texts cyclically: new letter i shows original option (i + k) mod 5."""
    lines = prompt.split('\n')
    where = [i for i, line in enumerate(lines) if OPTION_LINE.match(line)]
    if len(where) != 5 or [OPTION_LINE.match(lines[i]).group(1) for i in where] != list(LETTERS) \
            or where != list(range(where[0], where[0] + 5)):
        raise ValueError('Expected exactly one contiguous A..E option block')
    texts = [OPTION_LINE.match(lines[i]).group(2) for i in where]   # line-based: substring / duplicate options are fine
    out = list(lines)
    for i, idx in enumerate(where):
        out[idx] = f' {LETTERS[i]}: {texts[(i + k) % 5]}'
    return '\n'.join(out)


def map_back(values, k):
    """values indexed by shown letter -> indexed by original option (original j was shown at (j - k) mod 5)."""
    return [values[(j - k) % 5] for j in range(5)]


def ensemble(score_lists):
    probs = [[math.exp(v) for v in renormalize(s)] for s in score_lists]
    mean = [sum(p[i] for p in probs) / len(probs) for i in range(5)]
    return [math.log(max(m, 1e-300)) for m in mean]


def arm_scores(passes):
    """passes: {pass: normalized log-probs (original option order)} for one text -> {arm: scores}."""
    out = {p: passes[p] for p in ('u16_h252', 'u16_h364', 'u8_h364')}
    for name, members in ENSEMBLES.items():
        out[name] = ensemble([passes[m] for m in members])
    return out


def comparisons():
    out = []
    for t in TEXTS:
        for s in NEW:
            out.append(('1_primary_vs_anchor', f'{t}+{s}', f'{t}+u16_h252'))
        out.append(('2_resolution_same_tokens', f'{t}+u8_h364', f'{t}+u16_h364'))
    for s in ('u16_h252',) + NEW:
        out.append(('3_captions_with_frames', f'full+{s}', f'qonly+{s}'))
    return out


def evaluate(scores, gold, dev, rest):
    """scores: {uid: {scored arm: normalized log-probs in original option order}}."""
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest)
    arms = {}
    for u in ids:
        arms[u] = {}
        for t in TEXTS:
            for name, v in arm_scores({p: scores[u][f'{t}+{p}'] for p in PASSES}).items():
                arms[u][f'{t}+{name}'] = v
    pred = {a: {u: argmax(arms[u][a]) for u in ids} for a in ARMS}
    value = dict(version=VERSION, correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in us)
                                              for g, us in groups.items()} for a in ARMS}, comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    # position bias of single passes: how often each shown letter is chosen
    shown = {}
    for t in TEXTS:
        for p in ('u16_h252',) + tuple(f'u16_h252_r{k}' for k in ROTATIONS):
            k = rotation(p)
            counts = [0] * 5
            for u in ids:
                j = argmax(scores[u][f'{t}+{p}'])
                counts[(j - k) % 5] += 1
            shown[f'{t}+{p}'] = counts
    value['chosen_letter_counts_as_shown'] = shown
    value['gold_letter_counts'] = [sum(int(gold[u]) == i for u in ids) for i in range(5)]
    return value
