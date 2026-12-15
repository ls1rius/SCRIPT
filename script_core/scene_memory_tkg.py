"""Scheme W-L3: the W-L2 scene memory as temporal quadruples (subject, verb, object, time).

Scenes, keyframes, captions and the coarse memory (entities / relations, which objects are kept) are exactly
those of W-L2. Two things are added, both question-free at build time:
  time shown      every relation keeps the first and last second it was captioned inside its scene; the reader
                  sees "C cut onion (x7, 12-31s)" instead of "C cut onion (x7)"                     (tmem)
  time retrieval  at query time, temporal cue words of the question (no options) choose the scenes whose
                  caption lines are attached:
                    before X / after X   anchor scene = best word match of the clause after the cue (coarse
                                         memory + raw captions), plus the scene before / after it
                    start / end cues     the first two / last two scenes (both cues: first and last scene)
                    change cues          earliest and latest scene matching a question word (entity time
                                         line end points); no match: first and last scene
                    no cue               the W-L2 word look-up, unchanged                          (trelook_text)
Gold labels are read only in `evaluate`.
"""
from collections import Counter
import re

from . import unit_stats as us
from . import scene_memory_lavila as lm
from .frame_clean import paired, helps
from .reader_calibration import argmax

VERSION = 'scheme-WL3-lavila-temporal-quadruples-v1'
ARMS = ('qonly+key', 'full+key', 'lmem', 'lmem+key', 'tmem', 'tmem+key',
        'mrelook_text', 'trelook_text', 'tboth_text')
CUES = dict(
    before=re.compile(r'\b(before|prior to)\b'),
    after=re.compile(r'\b(after|following)\b'),
    start=re.compile(r'\b(beginning|initially|at first|at the start|start of|begins?|starts?|'
                     r'first (?:half|part|step|action|task|few|thing))\b'),
    end=re.compile(r'\b(at the end|end of|towards? the end|by the end|to the end|start to finish|finally|eventually|'
                   r'lastly|ending|(?:final|last) (?:half|part|step|stage|action|task|few|thing))\b'),
    change=re.compile(r'\b(chang\w+|shift\w*|transition\w*|progress\w*|evol\w+|sequence|order of|'
                      r'over the course|over time|from the beginning to)\b'))


def build_memory_t(caps, bounds, support=lm.SUPPORT):
    """W-L2 memory plus, per kept relation, [first second, last second] inside the scene."""
    u = {t: lm.full_units(x) for t, x in caps.items()}
    clip = Counter(n for v in u.values() for n in v['objects'] + [h for _, h in v['mods']])
    ok = lambda n: clip[n] >= support
    scenes = []
    for a, b in bounds:
        ents, rels, first, last = Counter(), Counter(), {}, {}
        for t in [t for t in range(a, b) if t in u]:
            v = u[t]
            objs = [n for n in v['objects'] if ok(n)]
            if v['objects'] and not objs:
                continue
            mods = [(p, n) for p, n in v['mods'] if ok(n)]
            for n in objs + [n for _, n in mods]:
                if n not in us.GENERIC:
                    ents[n] += 1
                    first.setdefault(n, t)
            if v['verb']:
                r = ' '.join([v['subject'], v['verb']] + ([' and '.join(objs)] if objs else [])
                             + [f'{p} {n}' for p, n in mods])
                rels[r] += 1
                first.setdefault(r, t)
                last[r] = t
        order = lambda c, k: [x for x, _ in sorted(c.items(), key=lambda x: (-x[1], first[x[0]], x[0]))][:k]
        kept = order(rels, lm.MAX_RELATIONS2)
        scenes.append(dict(entities=order(ents, lm.MAX_ENTITIES2), relations=[[r, rels[r]] for r in kept],
                           spans=[[first[r], last[r]] for r in kept]))
    return scenes


def render_scene_t(i, bound, scene, detail=()):
    a, b = bound
    parts = [f'Scene {i + 1} [{a}-{b}s]:']
    if scene['entities']:
        parts.append('Entities: ' + ', '.join(scene['entities']) + '.')
    if scene['relations']:
        parts.append('Relations: ' + '; '.join(
            f'{r} ({s}s)' if n == 1 else f'{r} (x{n}, {s}-{e}s)'
            for (r, n), (s, e) in zip(scene['relations'], scene['spans'])) + '.')
    if len(parts) == 1:
        parts.append('no confirmed caption units.')
    line = ' '.join(parts)
    if detail:
        line += '\n  Captions of this scene (looked up for a question): ' + ' | '.join(detail)
    return line


def render_memory_t(bounds, scenes, caps, looked=()):
    looked = set(looked)
    return '\n'.join(render_scene_t(i, bounds[i], scenes[i], lm.detail_lines(caps, bounds[i]) if i in looked else ())
                     for i in range(len(bounds)))


def scene_hits(words, scenes, caps, bounds):
    """Per scene: the given words found in its coarse memory or raw caption lines."""
    out = []
    for s, (a, b) in zip(scenes, bounds):
        vocab = lm.scene_vocabulary(s) | {us.norm(w) for t in range(a, b) if t in caps for w in us.words(caps[t])}
        out.append(sorted(set(words) & vocab))
    return out


def temporal_targets(question, scenes, word_targets, caps, bounds):
    """-> (scene indices, info). Question text only; `word_targets` is the W-L2 look-up (used without a cue)."""
    q, k = question.lower(), len(scenes)
    cues = [c for c in CUES if CUES[c].search(q)]
    info = dict(cues=cues)
    clamp = lambda xs: sorted({min(max(x, 0), k - 1) for x in xs})
    for kind in ('before', 'after'):
        m = CUES[kind].search(q)
        if not m:
            continue
        words = lm.question_words(re.split(r'[,.?;]', q[m.end():])[0])
        hits = scene_hits(words, scenes, caps, bounds)
        if words and any(hits):
            anchor = max(range(k), key=lambda i: (len(hits[i]), -i))
            return clamp([anchor, anchor - 1 if kind == 'before' else anchor + 1]), dict(
                info, rule=kind, anchor=anchor, anchor_words=hits[anchor])
    if 'start' in cues and 'end' in cues:
        return clamp([0, k - 1]), dict(info, rule='start+end')
    if 'start' in cues:
        return clamp([0, 1]), dict(info, rule='start')
    if 'end' in cues:
        return clamp([k - 2, k - 1]), dict(info, rule='end')
    if 'change' in cues:
        hits = scene_hits(lm.question_words(question), scenes, caps, bounds)
        found = [i for i in range(k) if hits[i]]
        if len(found) >= 2:
            return clamp([found[0], found[-1]]), dict(info, rule='change_entity_span')
        return clamp([0, k - 1]), dict(info, rule='change_first_last')
    return sorted(word_targets), dict(info, rule='none')


def comparisons():
    return [('1_time_shown', 'tmem', 'lmem'), ('1_time_shown', 'tmem+key', 'lmem+key'),
            ('1_time_shown', 'tmem+key', 'full+key'),
            ('2_time_retrieval', 'trelook_text', 'mrelook_text'), ('2_time_retrieval', 'trelook_text', 'lmem+key'),
            ('3_both', 'tboth_text', 'mrelook_text'), ('3_both', 'tboth_text', 'trelook_text'),
            ('3_both', 'tboth_text', 'full+key')]


def evaluate(scores, gold, dev, rest, subsets=None):
    """subsets: {name: [ids]} extra groups (temporal-cue questions, change/compare category)."""
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest, **(subsets or {}))
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in ARMS}
    value = dict(version=VERSION, group_sizes={g: len(v) for g, v in groups.items()},
                 correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in v) for g, v in groups.items()}
                          for a in ARMS}, comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], v, gold) for g, v in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    return value
