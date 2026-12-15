"""Scheme W-L6: look-up aimed at telling the reader's top-2 options apart, with rare-word weighting.

Same data, keyframes, coarse memory and trigger as W-L5 (lmem+key top-2 margin; threshold on Dev-300).
Changes against W-L5:
  rare-word weighting  a word's weight in a clip is log(N / df) (N caption seconds, df seconds whose caption
                       has the word); words in more than MAX_DF of the seconds are ignored; a second's score is
                       the summed weight of the query words in its caption
  option contrast      the reader's top-2 options under lmem+key (question-time scores, no labels); words of one
                       option that are in neither the other option nor the question are searched; best 4 seconds
                       per option (8 in all; slots unused by one side go to the other)                (opt_look)
  model contrast       the model reads the question, the two top options and the coarse memory, and names one
                       visible object or action that would tell them apart; searched with the weighting (gen_look)
  weighting only       the W-L5 look-for phrase, searched with the weighting                          (idf_look)
Found seconds: their caption lines are attached and the frames at those seconds are added. Nothing found:
no captions, 8 uniform frames (as in W-L5). Controls for opt_look: same captions, same number of frames at
random / uniform seconds. Gold labels are read only in `evaluate`.
"""
import math

from . import unit_stats as us
from . import scene_memory_lavila as lm
from . import scene_memory_look as lk
from .scene_memory import spread_in
from .frame_clean import paired, helps
from .reader_calibration import argmax

VERSION = 'scheme-WL6-option-contrast-rare-word-lookup-v1'
N_LOOK = lk.N_LOOK
PER_OPTION = 4
MAX_DF = 0.2
CONTRAST_PROMPT = (
    'Below is a coarse memory of a first-person video (scenes with entities and relations from automatic '
    'captions; C is the camera wearer), a question about the video, and the two most likely answers.\n\n'
    'Memory:\n{memory}\n\nQuestion: {question}\nAnswer 1: {a}\nAnswer 2: {b}\n\n'
    'Which ONE visible object or action in the video would tell these two answers apart? Reply with a short '
    'phrase of at most six words, in the words a caption would use (for example: "C wipes the tiles" or '
    '"paint brush"). Reply with the phrase only.')
ARMS = ('lmem+key', 'opt_look', 'opt_random', 'opt_uniform', 'gen_look', 'idf_look')
SHARED_WL2 = ('qonly+key', 'qonly+uniform16', 'full+key', 'full+uniform16')
SHARED_WL5 = ('look', 'look_random', 'look_uniform')
MAIN = 'opt_look'
CONTROLS = ('opt_random', 'opt_uniform')


def contrast_prompt(question, memory_text, a, b):
    return CONTRAST_PROMPT.format(memory=memory_text, question=question, a=a, b=b)


def top2(scores):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return order[0], order[1]


def caption_words(caps):
    return {t: {us.norm(w) for w in us.words(x)} for t, x in caps.items()}


def weights(words, cw):
    """word -> log(N/df) for words present in < MAX_DF of the caption seconds (others dropped)."""
    n = len(cw)
    out = {}
    for w in set(words):
        df = sum(w in v for v in cw.values())
        if df and df / n <= MAX_DF:
            out[w] = math.log(n / df)
    return out


def ranked(wts, cw, keys, n, gap, taken=()):
    """Best seconds by summed weight; equal-score tiers larger than the free slots are spread over time."""
    score = {}
    for t, v in cw.items():
        if t in keys:
            continue
        s = sum(wts[w] for w in v if w in wts)
        if s > 0:
            score[t] = round(s, 6)
    tiers = {}
    for t in sorted(score):
        tiers.setdefault(score[t], []).append(t)
    out, taken = [], list(taken)
    ok = lambda t: all(abs(t - s) >= gap for s in out + taken)
    for k in sorted(tiers, reverse=True):
        cand = [t for t in tiers[k] if ok(t)]
        while cand and len(out) < n:
            need = n - len(out)
            pick = cand if len(cand) <= need else [cand[j] for j in spread_in(0, len(cand), need)]
            added = False
            for t in pick:
                if len(out) < n and ok(t):
                    out.append(t); added = True
            cand = [t for t in cand if t not in out and ok(t)]
            if not added:
                break
        if len(out) == n:
            break
    return sorted(out), len(score)


def finish(uid, found, keys, rule_found, extra):
    if found:
        look, rule = sorted(found), rule_found
    else:
        look, rule = lk.uniform_seconds(keys, N_LOOK), 'not_found_uniform'
    n = len(look)
    return dict(found=sorted(found), look=look, random=lk.random_seconds(uid, keys, n),
                uniform=lk.uniform_seconds(keys, n), rule=rule, **extra)


def option_plan(uid, question, options, scores, caps, keys, gap=lk.MIN_GAP):
    a, b = top2(scores)
    qw = set(lm.question_words(question))
    wa, wb = set(lm.question_words(options[a])), set(lm.question_words(options[b]))
    only_a, only_b = sorted(wa - wb - qw), sorted(wb - wa - qw)
    cw = caption_words(caps)
    ka, kb = weights(only_a, cw), weights(only_b, cw)
    sa, ha = ranked(ka, cw, keys, PER_OPTION, gap)
    sb, hb = ranked(kb, cw, keys, PER_OPTION, gap, taken=sa)
    # unused slots of one side go to the other
    if len(sa) < PER_OPTION and len(sb) == PER_OPTION:
        sb, hb = ranked(kb, cw, keys, N_LOOK - len(sa), gap, taken=sa)
    elif len(sb) < PER_OPTION and len(sa) == PER_OPTION:
        sa, ha = ranked(ka, cw, keys, N_LOOK - len(sb), gap, taken=sb)
    return finish(uid, sa + sb, keys, 'found', dict(
        top2=[a, b], only_words=[only_a, only_b], used_words=[sorted(ka), sorted(kb)], seconds=[sa, sb],
        matching_seconds=[ha, hb]))


def phrase_plan(uid, phrase, caps, keys, gap=lk.MIN_GAP):
    words = lm.question_words(phrase)
    cw = caption_words(caps)
    wts = weights(words, cw)
    found, hits = ranked(wts, cw, keys, N_LOOK, gap)
    return finish(uid, found, keys, 'found', dict(phrase=phrase, words=words, used_words=sorted(wts),
                                                  matching_seconds=hits))


def looked_block(found, caps):
    if not found:
        return ''
    return '\nCaptions at looked-up seconds: ' + ' | '.join(f'{t}s {caps[t]}' for t in sorted(found))


def comparisons():
    return [('1_all', 'opt_look', 'lmem+key'), ('1_all', 'opt_look', 'opt_random'),
            ('1_all', 'opt_look', 'opt_uniform'), ('1_all', 'gen_look', 'lmem+key'),
            ('1_all', 'gen_look', 'opt_random'), ('1_all', 'idf_look', 'look'), ('1_all', 'idf_look', 'opt_random'),
            ('1_all', 'opt_look', 'look'), ('1_all', 'opt_look', 'qonly+key'),
            ('1_all', 'opt_look', 'qonly+uniform16'), ('1_all', 'gen_look', 'qonly+key')]


GRID = lk.GRID
margin = lk.margin
selective = lk.selective


def evaluate(scores, gold, dev, rest, subsets=None):
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest, **(subsets or {}))
    arms = ARMS + SHARED_WL2 + SHARED_WL5
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in arms}
    value = dict(version=VERSION, group_sizes={g: len(v) for g, v in groups.items()},
                 correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in v) for g, v in groups.items()} for a in arms},
                 comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], v, gold) for g, v in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    sel, picks = {}, {}
    alts = ('opt_look', 'gen_look', 'idf_look', 'opt_random', 'opt_uniform', 'look', 'look_random')
    for alt in alts:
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
    for main in ('opt_look', 'gen_look', 'idf_look'):
        t = sel[main]['threshold_chosen_on_dev']
        for alt in ('opt_random', 'opt_uniform', 'look_random'):
            p = selective(scores, ids, 'lmem+key', alt, t)
            sel[main]['vs_' + alt + '_same_threshold'] = {g: paired(picks[main], p, v, gold) for g, v in groups.items()}
            sel[main]['vs_' + alt + '_same_threshold']['helps_on_rest'] = helps(
                sel[main]['vs_' + alt + '_same_threshold']['rest'])
    value['selective'] = sel
    return value
