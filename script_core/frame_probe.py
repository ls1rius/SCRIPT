"""Plan A probe: does looking at frames help where the caption reader is unsure?

Same reader, same letter scoring as reader_calibration (log-probs of A..E after
the reader prefix "prediction:"). Three inputs per question:
  text         the archived SCRIPT reader input (kept_time), unchanged
  text_frames  the same input with FRAME_COUNT uniformly sampled frames placed
               before it, plus one line saying what the frames are
  frames_only  the question-only reader input with the same frames (no captions)

Policies (all paired against `text`):
  text_frames     always use text_frames
  frames_only     always use frames_only
  selective       use text_frames only when the text max letter probability < t
  selective_top2  same, but the switch may only pick between the text top-2 letters
The threshold t is chosen on Dev-300 only (ties -> the smaller t, i.e. fewer
switches) and reported on Rest-200. Gold labels are read only
in `evaluate`.
"""
import math

from .reader_calibration import argmax, exact_mcnemar

VERSION = 'frame-probe-A-v1'
FRAME_COUNT = 16
FRAME_HEIGHT = 252                   # 640x360 -> 448x252, 480x360 -> 336x252 (multiples of 28)
CLIP_SECONDS = 180
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01)   # 1.01 = switch every question
FRAME_NOTE = ('The following are {n} video frames sampled uniformly from the same clip, each labeled with its time '
              'in seconds. They are additional evidence; the text description follows after them.')


def frame_times(count=FRAME_COUNT, seconds=CLIP_SECONDS):
    return [int((i + 0.5) * seconds / count) for i in range(count)]


def frame_size(width, height):
    w = max(28, round(width * FRAME_HEIGHT / height / 28) * 28)
    return w, FRAME_HEIGHT


def top2(values):
    return sorted(range(len(values)), key=lambda i: (-values[i], i))[:2]


def choose(s, policy, threshold):
    """s: {'text': [...], 'text_frames': [...], 'frames_only': [...]} renormalized letter log-probs."""
    text = s['text']
    if policy in ('text', 'text_frames', 'frames_only'):
        return argmax(s[policy])
    unsure = math.exp(max(text)) < threshold
    if not unsure:
        return argmax(text)
    if policy == 'selective':
        return argmax(s['text_frames'])
    if policy == 'selective_top2':
        a, b = top2(text)
        return a if s['text_frames'][a] >= s['text_frames'][b] else b
    raise ValueError(policy)


def predictions(scores, policy, threshold=None):
    return {u: choose(s, policy, threshold) for u, s in scores.items()}


def paired(pred, base, ids, gold):
    fixed = sum(pred[u] == int(gold[u]) and base[u] != int(gold[u]) for u in ids)
    lost = sum(base[u] == int(gold[u]) and pred[u] != int(gold[u]) for u in ids)
    return dict(correct=sum(pred[u] == int(gold[u]) for u in ids), n=len(ids), corrected=fixed, regressed=lost,
                p_exact_mcnemar=exact_mcnemar(fixed, lost), answers_changed=sum(pred[u] != base[u] for u in ids))


def select_threshold(scores, policy, dev, gold):
    best = None
    for t in THRESHOLDS:                     # ascending; strict > keeps the smaller threshold on ties
        pred = predictions({u: scores[u] for u in dev}, policy, t)
        correct = sum(pred[u] == int(gold[u]) for u in dev)
        if best is None or correct > best[1]:
            best = (t, correct)
    return best


def evaluate(scores, gold, dev, rest):
    ids = dev + rest
    base = predictions(scores, 'text')
    value = dict(version=VERSION, dev=len(dev), rest=len(rest), thresholds=list(THRESHOLDS), policies={})
    for policy in ('text', 'text_frames', 'frames_only'):
        pred = predictions(scores, policy)
        value['policies'][policy] = dict(all500=paired(pred, base, ids, gold), dev=paired(pred, base, dev, gold),
                                         rest=paired(pred, base, rest, gold))
    for policy in ('selective', 'selective_top2'):
        t, dev_correct = select_threshold(scores, policy, dev, gold)
        pred = predictions(scores, policy, t)
        value['policies'][policy] = dict(
            selected_threshold=t, dev_correct_at_selected=dev_correct, switched_rest=sum(
                math.exp(max(scores[u]['text'])) < t for u in rest),
            dev=paired(pred, base, dev, gold), rest=paired(pred, base, rest, gold),
            sweep_all500={str(x): sum(p == int(gold[u]) for u, p in predictions(scores, policy, x).items())
                          for x in THRESHOLDS})
    unsure = [u for u in ids if math.exp(max(scores[u]['text'])) < 0.8]
    value['unsure_below_0.8'] = dict(n=len(unsure), **{p: sum(choose(scores[u], p, None) == int(gold[u]) for u in unsure)
                                                      for p in ('text', 'text_frames', 'frames_only')})
    return value


# ---- Evidence-guided frame choice (follow-up probe) ----
SELECT_VERSION = 'frame-select-probe-v1'


def guided_times(evidence_seconds, count=FRAME_COUNT, seconds=CLIP_SECONDS):
    """Frames at SCRIPT 'direct' evidence times; filled by farthest-point seconds; uniform when no evidence.

    More than `count` evidence seconds -> `count` of them evenly spaced by rank.
    """
    chosen = sorted({int(s) for s in evidence_seconds if 0 <= int(s) < seconds})
    if not chosen:
        return frame_times(count, seconds)
    if len(chosen) > count:
        chosen = [chosen[int((i + 0.5) * len(chosen) / count)] for i in range(count)]
    while len(chosen) < count:
        best = max(range(seconds), key=lambda t: (min(abs(t - c) for c in chosen), -t))
        chosen = sorted(chosen + [best])
    return chosen


def compare(a, b, ids, gold):
    """Paired a vs b; both are {uid: option}."""
    return paired(a, b, ids, gold)
