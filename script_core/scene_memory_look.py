"""Scheme W-L5: confidence-triggered look-up, captions first, then the frames of the found caption seconds.

Memory, scenes, keyframes and captions are exactly those of W-L2 (coarse scene memory from LaViLa captions).
Per question, at query time:
  1. the reader reads coarse memory + scene keyframes (lmem+key); its top-2 margin is the trigger
     (threshold chosen on Dev-300 only, applied in `evaluate`)
  2. the model reads the question (no options) and the coarse memory (text only) and names ONE object or
     action it still needs to find ("look-for" phrase)
  3. the phrase words are searched in the raw LaViLa caption line of every second; the best-matching
     seconds (most phrase words, then earliest; >= MIN_GAP apart, keyframe seconds skipped) are kept, up to
     N_LOOK
  4. found: the caption lines of those seconds are attached and the frames at those seconds are added
     not found (bottom reached, nothing in the captions): no captions; N_LOOK uniform frames over the clip
Controls use the same attached captions and the same number of frames: random seconds (seeded by the
question id) and uniform seconds. Gold labels are read only in `evaluate`.
"""
import hashlib
import random

from . import unit_stats as us
from . import scene_memory_lavila as lm
from .scene_memory import spread_in
from .frame_clean import paired, helps
from .reader_calibration import argmax

VERSION = 'scheme-WL5-confidence-triggered-caption-grounded-frames-v1'
N_LOOK = 8
MIN_GAP = 2
SECONDS = 180
MAX_NEW = 24
LOOK_PROMPT = (
    'Below is a coarse memory of a first-person video (scenes with entities and relations from automatic '
    'captions; C is the camera wearer) and a question about the video.\n\n'
    'Memory:\n{memory}\n\nQuestion: {question}\n\n'
    'To answer the question, which ONE object or action do you still need to look for in the video? '
    'Reply with a short phrase of at most six words, in the words a caption would use '
    '(for example: "C cuts the onion" or "screwdriver"). Reply with the phrase only.')
ARMS = ('lmem+key', 'look_text', 'look', 'look_frames_only', 'look_random', 'look_uniform')
SHARED = ('qonly+key', 'qonly+uniform16', 'full+key', 'full+uniform16', 'mrelook_text')


def look_prompt(question, memory_text):
    return LOOK_PROMPT.format(memory=memory_text, question=question)


def clean_phrase(text):
    line = (text or '').strip().split('\n')[0].strip().strip('"\'`.').strip()
    return line[:120]


def phrase_words(phrase):
    return lm.question_words(phrase)


def found_seconds(words, caps, keys, n=N_LOOK, gap=MIN_GAP):
    """Seconds whose caption line contains the most phrase words (>=1). Tiers of equal word count are taken
    from the best down; inside a tier larger than the remaining slots, picks are spread evenly over time
    (so a generic phrase matching many seconds does not crowd the clip start). Picks are >= gap apart."""
    words = set(words)
    tiers = {}
    for t in sorted(caps):
        if t in keys:
            continue
        k = len(words & {us.norm(w) for w in us.words(caps[t])})
        if k:
            tiers.setdefault(k, []).append(t)
    out = []
    for k in sorted(tiers, reverse=True):
        cand = [t for t in tiers[k] if all(abs(t - s) >= gap for s in out)]
        while cand and len(out) < n:
            need = n - len(out)
            pick = cand if len(cand) <= need else [cand[j] for j in spread_in(0, len(cand), need)]
            added = False
            for t in pick:
                if len(out) < n and all(abs(t - s) >= gap for s in out):
                    out.append(t); added = True
            cand = [t for t in cand if t not in out and all(abs(t - s) >= gap for s in out)]
            if not added:
                break
        if len(out) == n:
            break
    return sorted(out), sum(len(v) for v in tiers.values())


def pool(keys, seconds=SECONDS):
    return [t for t in range(seconds) if t not in keys]


def uniform_seconds(keys, n):
    p = pool(keys)
    return sorted(p[j] for j in spread_in(0, len(p), n)) if n and p else []


def random_seconds(uid, keys, n):
    rng = random.Random(int(hashlib.sha256(('wl5:' + uid).encode()).hexdigest()[:16], 16))
    p = pool(keys)
    return sorted(rng.sample(p, min(n, len(p))))


def plan(uid, phrase, caps, keys):
    """-> dict(words, found, look, random, uniform, rule, caption_hits)."""
    words = phrase_words(phrase)
    found, n_hits = found_seconds(words, caps, keys)
    if found:
        look, rule = found, 'found'
    else:
        look, rule = uniform_seconds(keys, N_LOOK), 'not_found_uniform'
    n = len(look)
    return dict(words=words, found=found, look=look, random=random_seconds(uid, keys, n),
                uniform=uniform_seconds(keys, n), rule=rule, caption_hits=n_hits)


def found_block(phrase, found, caps):
    if not found:
        return ''
    return (f'\nCaptions found when looking for "{phrase}": '
            + ' | '.join(f'{t}s {caps[t]}' for t in found))


def comparisons():
    return [('1_lookup_all', 'look', 'lmem+key'), ('1_lookup_all', 'look', 'look_text'),
            ('1_lookup_all', 'look', 'look_random'), ('1_lookup_all', 'look', 'look_uniform'),
            ('1_lookup_all', 'look', 'look_frames_only'), ('1_lookup_all', 'look_text', 'lmem+key'),
            ('1_lookup_all', 'look', 'qonly+key'), ('1_lookup_all', 'look', 'full+key'),
            ('1_lookup_all', 'look', 'qonly+uniform16'), ('1_lookup_all', 'look', 'mrelook_text')]


def margin(values):
    return lm.margin(values)


def selective(scores, ids, base, alt, tau):
    return {u: argmax(scores[u][alt] if margin(scores[u][base]) < tau else scores[u][base]) for u in ids}


GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01)


def evaluate(scores, gold, dev, rest, subsets=None):
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest, **(subsets or {}))
    arms = ARMS + SHARED
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in arms}
    value = dict(version=VERSION, group_sizes={g: len(v) for g, v in groups.items()},
                 correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in v) for g, v in groups.items()} for a in arms},
                 comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], v, gold) for g, v in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    sel, picks = {}, {}
    for alt in ('look', 'look_text', 'look_random', 'look_uniform', 'look_frames_only'):
        best = max(GRID, key=lambda t: (sum(selective(scores, dev, 'lmem+key', alt, t)[u] == int(gold[u])
                                            for u in dev), -t))
        p = selective(scores, ids, 'lmem+key', alt, best)
        picks[alt] = p
        sel[alt] = dict(threshold_chosen_on_dev=best,
                        looked={g: sum(margin(scores[u]['lmem+key']) < best for u in v) for g, v in groups.items()},
                        correct={g: sum(p[u] == int(gold[u]) for u in v) for g, v in groups.items()},
                        vs_lmem_key={g: paired(p, pred['lmem+key'], v, gold) for g, v in groups.items()},
                        vs_qonly_key={g: paired(p, pred['qonly+key'], v, gold) for g, v in groups.items()})
        sel[alt]['helps_on_rest'] = helps(sel[alt]['vs_lmem_key']['rest'])
    # same threshold as the main arm, so controls differ only in what is looked at
    t = sel['look']['threshold_chosen_on_dev']
    for alt in ('look_text', 'look_random', 'look_uniform', 'look_frames_only'):
        p = selective(scores, ids, 'lmem+key', alt, t)
        sel['look']['vs_' + alt + '_same_threshold'] = {g: paired(picks['look'], p, v, gold) for g, v in groups.items()}
    value['selective'] = sel
    return value
