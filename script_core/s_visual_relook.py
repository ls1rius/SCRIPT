"""Scheme S (v1, reader layer): gap-driven visual re-look on top of the R+ ranked_rq reader input
(scheme R 0-9 scoring on the Q4+ kept rows, 60% budget, chronological).

When captions leave the reader undecided, the same Qwen2.5-VL-7B
  1. plan     names ONE visible detail that would separate the reader's top-2 options and where it
              should be visible (text only; sees the base evidence, question and options),
  2. observe  looks at FRAMES frames in those seconds (no question/options; only the detail) and
              writes a short visible observation,
  3. answer   the unchanged base (ranked_rq) reader input with the observation added as one evidence line.

Controls with the same frame count isolate where the gain would come from:
  uniform_obs     same detail, observation from uniformly spaced frames (targeting vs. just looking)
  targeted_frames base input plus the targeted frames as images (no written observation)
  uniform_frames  base input plus uniformly spaced frames as images
Unit-driven variant (no planner call; script_core/unit_stats.option_checks):
  unit_obs        objects named by some but not all options and located in the captions (least supported
                  first) fix what to check and at which seconds; same observer, same evidence line.
                  Questions without such an object keep the base scores (counted).
Every arm is scored for every question; trigger policies (always / text max-prob < t) are applied
afterwards, t chosen on Dev-300 only.
"""
import math
import re

from .reader_calibration import argmax, exact_mcnemar

VERSION = 'S-visual-relook-reader-v1'
FRAMES = 8
CLIP_SECONDS = 180
FRAME_HEIGHT = 364
PLAN_MAX_TOKENS = 96
OBSERVE_MAX_TOKENS = 96
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01)    # 1.01 = every question
ARMS = ('base', 'relook_obs', 'uniform_obs', 'targeted_frames', 'uniform_frames', 'unit_obs')
START = '  Description: '
END = '\n\n###\n\n Questions:'

PLAN_PROMPT = """You help answer a multiple-choice question about a {seconds}-second first-person video recorded by C.
The text evidence below is automatic frame captions. They often miss or mistake objects, their appearance, the place and spatial details.
A reader using only this text is undecided between option {a} and option {b}.

Evidence:
{evidence}

Question: {question}
Options:
{options}

Name ONE visual detail that, checked in the video frames, would best tell the correct option apart, and the time ranges in seconds (0-{last}) where the evidence suggests it is visible. If it could be anywhere, write ALL.
Answer in exactly two lines:
DETAIL: <a short question about something visible>
TIMES: <start-end>, <start-end> or ALL"""

OBSERVE_PROMPT = """These frames come from a first-person video recorded by the camera wearer, called C. Each frame is labeled with its time in seconds.
Check: {detail}
Answer in at most two short complete sentences that name the objects you see. Describe only what is visible in these frames. If it cannot be seen, write "Not visible in these frames." Do not guess."""

FRAME_NOTE = {'targeted': 'The following {n} video frames come from the same clip at the times most relevant to the '
                          'question, each labeled with its time in seconds. They are additional evidence; the text '
                          'description follows after them.',
              'uniform': 'The following {n} video frames are sampled uniformly from the same clip, each labeled with '
                         'its time in seconds. They are additional evidence; the text description follows after them.'}


def frame_size(width, height):
    w = max(28, round(width * FRAME_HEIGHT / height / 28) * 28)
    return w, FRAME_HEIGHT


def letter(i):
    return chr(65 + i)


def top2(values):
    return sorted(range(len(values)), key=lambda i: (-values[i], i))[:2]


def evidence_of(prompt):
    i, j = prompt.index(START), prompt.index(END)
    return prompt[i + len(START):j].strip()


def plan_prompt(final, question, options, scores):
    a, b = top2(scores)
    opts = '\n'.join(f'{letter(i)}: {o}' for i, o in enumerate(options))
    return PLAN_PROMPT.format(seconds=CLIP_SECONDS, last=CLIP_SECONDS - 1, a=letter(a), b=letter(b),
                              evidence=evidence_of(final['prompts'][0]), question=question, options=opts)


def parse_plan(text):
    """-> (detail or None, [(start, end)] or 'ALL' or None)."""
    detail = times = None
    for line in text.splitlines():
        m = re.match(r'\s*\**\s*DETAIL\s*\**\s*:\s*(.+)', line, re.I)
        if m and detail is None:
            detail = m.group(1).strip().strip('*').strip() or None
        m = re.match(r'\s*\**\s*TIMES?\s*\**\s*:\s*(.+)', line, re.I)
        if m and times is None:
            body = m.group(1)
            if re.search(r'\ball\b', body, re.I):
                times = 'ALL'
            else:
                ranges = []
                for a, b in re.findall(r'(\d{1,3})\s*(?:s|sec)?\s*(?:-|–|to)\s*(\d{1,3})', body):
                    a, b = int(a), int(b)
                    ranges.append((min(a, b), max(a, b)))
                for single in re.findall(r'(?<![\d-])(\d{1,3})(?!\s*(?:s|sec)?\s*(?:-|–|to|\d))', re.sub(
                        r'(\d{1,3})\s*(?:s|sec)?\s*(?:-|–|to)\s*(\d{1,3})', '', body)):
                    ranges.append((int(single), int(single)))
                times = ranges or None
    return detail, times


def uniform_seconds(count=FRAMES, seconds=CLIP_SECONDS):
    return [int((i + 0.5) * seconds / count) for i in range(count)]


def targeted_seconds(times, count=FRAMES, seconds=CLIP_SECONDS):
    """Seconds inside the planned ranges, widened symmetrically until >= count, spread evenly.
    'ALL' or no usable range -> uniform (the record keeps which happened)."""
    if times in (None, 'ALL'):
        return uniform_seconds(count, seconds), 'uniform_fallback'
    ranges = [(max(0, a), min(seconds - 1, b)) for a, b in times if a < seconds]
    if not ranges:
        return uniform_seconds(count, seconds), 'uniform_fallback'
    pad = 0
    while True:
        pool = sorted({t for a, b in ranges for t in range(max(0, a - pad), min(seconds - 1, b + pad) + 1)})
        if len(pool) >= count or len(pool) == seconds:
            break
        pad += 1
    picked = [pool[int((i + 0.5) * len(pool) / count)] for i in range(count)]
    return picked, ('targeted' if pad == 0 else f'targeted_widened_{pad}')


def with_observation(final, seconds, observation):
    """Base reader input with one extra evidence line before the question block; nothing else changes."""
    prompt = final['prompts'][0]
    j = prompt.index(END)
    text = ' '.join(observation.split()).replace('"', "'")
    line = '\nVISUAL@[' + ','.join(map(str, seconds)) + '] "Visual check of frames: ' + text + '"'
    return dict(final, prompts=[prompt[:j] + line + prompt[j:]] + list(final['prompts'][1:]))


# ---------------------------------------------------------------- evaluation (gold only here)

def choose(s, arm, threshold):
    if arm == 'base' or threshold is None or math.exp(max(s['base'])) < threshold:
        return argmax(s[arm])
    return argmax(s['base'])


def paired(pred, base, ids, gold):
    fixed = sum(pred[u] == int(gold[u]) and base[u] != int(gold[u]) for u in ids)
    lost = sum(base[u] == int(gold[u]) and pred[u] != int(gold[u]) for u in ids)
    return dict(correct=sum(pred[u] == int(gold[u]) for u in ids), n=len(ids), corrected=fixed, regressed=lost,
                p_exact_mcnemar=exact_mcnemar(fixed, lost), answers_changed=sum(pred[u] != base[u] for u in ids))


def evaluate(scores, gold, dev, rest):
    ids = dev + rest
    pred = lambda arm, t: {u: choose(scores[u], arm, t) for u in ids}
    base = pred('base', None)
    value = dict(version=VERSION, dev=len(dev), rest=len(rest), thresholds=list(THRESHOLDS), arms={})
    for arm in ARMS[1:]:
        best = None
        for t in THRESHOLDS:
            p = pred(arm, t)
            c = sum(p[u] == int(gold[u]) for u in dev)
            if best is None or c > best[1]:
                best = (t, c)
        always, chosen = pred(arm, None), pred(arm, best[0])
        value['arms'][arm] = dict(
            always=dict(all=paired(always, base, ids, gold), dev=paired(always, base, dev, gold),
                        rest=paired(always, base, rest, gold)),
            selective=dict(threshold=best[0], triggered_rest=sum(math.exp(max(scores[u]['base'])) < best[0]
                                                                for u in rest),
                           dev=paired(chosen, base, dev, gold), rest=paired(chosen, base, rest, gold)),
            sweep_all={str(t): sum(p == int(gold[u]) for u, p in pred(arm, t).items()) for t in THRESHOLDS})
    value['base_correct'] = dict(all=sum(base[u] == int(gold[u]) for u in ids),
                                   dev=sum(base[u] == int(gold[u]) for u in dev),
                                   rest=sum(base[u] == int(gold[u]) for u in rest))
    direct = {}
    for a, b in (('relook_obs', 'uniform_obs'), ('targeted_frames', 'uniform_frames'), ('relook_obs', 'targeted_frames'),
                 ('relook_obs', 'uniform_frames'), ('unit_obs', 'relook_obs'), ('unit_obs', 'uniform_obs')):
        pa, pb = pred(a, None), pred(b, None)
        direct[f'{a}__vs__{b}'] = dict(all=paired(pa, pb, ids, gold), rest=paired(pa, pb, rest, gold))
    value['always_head_to_head'] = direct
    return value
