"""Scheme W-L4: knowledge-graph ideas on the W-L2/W-L3 LaViLa scene memory. Six variants, all rule-based
(no model writes text), all question-free at build time except the two retrieval rules:

  1 type look-up      (tyrelook_text) scenes ranked by question words matched exactly (weight 1) or through
                      a WordNet type layer (weight .5: a sense of the question word is a synonym / hypernym
                      within TYPE_DEPTH steps / derivational relative of a caption word; senses with
                      min_depth < TYPE_MIN_DEPTH unused); top 2 scenes get their caption lines.
                      A CPU check before scoring showed the type layer adds mostly generic matches.
  2 entity timeline   (etl) the same relations re-organised per entity: entity -> scenes, relations, seconds.
  3 hierarchy         (hier) clip overview -> activities (adjacent scenes merged when entity Jaccard >= .25)
                      -> scenes; activity/overview = aggregated top entities / relations with counts.
  4 graph diffusion   (pprelook_text) personalized PageRank on a scene-word graph (caption words, counts) with
                      scene-adjacency edges; seeds = question words in the graph weighted by inverse scene
                      frequency; top 2 scenes get their caption lines.
  5 verified triples  (vmem) memory rebuilt after dropping the seconds whose image-text similarity
                      (archived EVA-CLIP-8B features) is in the lowest VERIFY_DROP of the clip. On the 500
                      clips, object heads of the lowest quarter are confirmed by the official narration 32.7%
                      of the time, the highest quarter 50.9% (check run before scoring, no QA labels).
  6 event graph       (evg) the memory plus scene-to-scene changes: entities that appear / disappear and the
                      change of the main relation.
Retrieval arms without a hit fall back to the W-L2 look-up (identical input -> score copied).
Gold labels are read only in `evaluate`.
"""
from collections import Counter
import re

import numpy as np

from . import unit_stats as us
from . import scene_memory_lavila as lm
from .frame_clean import paired, helps
from .reader_calibration import argmax

VERSION = 'scheme-WL4-lavila-knowledge-graph-variants-v1'
TYPE_DEPTH, TYPE_MIN_DEPTH, TYPE_WEIGHT = 2, 4, 0.5
ACTIVITY_JACCARD = 0.25
PPR_DAMPING, PPR_ITERATIONS = 0.5, 50
VERIFY_DROP = 0.25
ETL_ENTITIES, ETL_OCCURRENCES = 15, 6
ARMS = ('qonly+key', 'full+key', 'lmem', 'lmem+key', 'mrelook_text',
        'tyrelook_text', 'etl', 'etl+key', 'hier+key', 'pprelook_text', 'vmem', 'vmem+key', 'evg+key')


def _rel_words(r):
    return {us.norm(w) for w in us.words(r)}


def _fmt(r, n, span=None):
    if span is None:
        return r if n == 1 else f'{r} (x{n})'
    s, e = span
    return f'{r} ({s}s)' if n == 1 else f'{r} (x{n}, {s}-{e}s)'


# ---------------------------------------------------------------- 2 entity timeline
def render_entity_timeline(bounds, tscenes):
    """tscenes: W-L3 temporal memory (entities, relations, spans per scene)."""
    total = Counter()
    for s in tscenes:
        for (r, n) in s['relations']:
            for e in s['entities']:
                if us.norm(e) in _rel_words(r):
                    total[e] += n
    ents = [e for e, _ in sorted(total.items(), key=lambda x: (-x[1], x[0]))][:ETL_ENTITIES]
    used = set()
    lines = []
    for e in ents:
        occ = []
        for i, s in enumerate(tscenes):
            for (r, n), sp in zip(s['relations'], s['spans']):
                if us.norm(e) in _rel_words(r):
                    occ.append((n, i, r, sp))
        keep = sorted(sorted(occ, key=lambda x: (-x[0], x[1]))[:ETL_OCCURRENCES], key=lambda x: (x[1], x[3][0]))
        used |= {(i, r) for _, i, r, _ in occ}
        lines.append(f'{e}: ' + '; '.join(f'Scene {i + 1} {_fmt(r, n, sp)}' for n, i, r, sp in keep) + '.')
    other = []
    for i, s in enumerate(tscenes):
        rest = [_fmt(r, n, sp) for (r, n), sp in zip(s['relations'], s['spans']) if (i, r) not in used]
        if rest:
            other.append(f'Scene {i + 1} [{bounds[i][0]}-{bounds[i][1]}s]: ' + '; '.join(rest) + '.')
    head = 'Entity timelines (entity: scene, relation, count, seconds):\n'
    scenes = 'Scenes: ' + ', '.join(f'{i + 1} [{a}-{b}s]' for i, (a, b) in enumerate(bounds)) + '.'
    return head + scenes + '\n' + '\n'.join(lines) + ('\nOther relations:\n' + '\n'.join(other) if other else '')


# ---------------------------------------------------------------- 3 hierarchy
def activities(scenes, threshold=ACTIVITY_JACCARD):
    groups = [[0]] if scenes else []
    for i in range(1, len(scenes)):
        a, b = set(scenes[i - 1]['entities']), set(scenes[i]['entities'])
        j = len(a & b) / len(a | b) if a | b else 0.0
        if j >= threshold:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _aggregate(scenes, idx, k_ent, k_rel):
    ents, rels = Counter(), Counter()
    for i in idx:
        for r, n in scenes[i]['relations']:
            rels[r] += n
            for e in scenes[i]['entities']:
                if us.norm(e) in _rel_words(r):
                    ents[e] += n
        for e in scenes[i]['entities']:
            ents[e] += 0
    pick = lambda c, k: sorted(c.items(), key=lambda x: (-x[1], x[0]))[:k]
    return pick(ents, k_ent), pick(rels, k_rel)


def render_hierarchy(bounds, scenes, caps):
    def part(ents, rels):
        out = []
        if ents:
            out.append('Entities: ' + ', '.join(e for e, _ in ents) + '.')
        if rels:
            out.append('Relations: ' + '; '.join(_fmt(r, n) for r, n in rels) + '.')
        return ' '.join(out) or 'no confirmed caption units.'
    groups = activities(scenes)
    lines = [f'Video overview [{bounds[0][0]}-{bounds[-1][1]}s, {len(bounds)} scenes, {len(groups)} activities]: '
             + part(*_aggregate(scenes, range(len(scenes)), 8, 6))]
    for g, idx in enumerate(groups):
        lines.append(f'Activity {g + 1} [{bounds[idx[0]][0]}-{bounds[idx[-1]][1]}s] (scenes {idx[0] + 1}-{idx[-1] + 1}): '
                     + part(*_aggregate(scenes, idx, 6, 4)))
        lines += ['  ' + lm.render_scene(i, bounds[i], scenes[i]) for i in idx]
    return '\n'.join(lines)


# ---------------------------------------------------------------- 6 event graph
def render_changes(bounds, scenes, k=4):
    lines = []
    for i in range(1, len(scenes)):
        a, b = scenes[i - 1], scenes[i]
        new = [e for e in b['entities'] if e not in a['entities']][:k]
        gone = [e for e in a['entities'] if e not in b['entities']][:k]
        ra = a['relations'][0][0] if a['relations'] else None
        rb = b['relations'][0][0] if b['relations'] else None
        bits = []
        if new:
            bits.append('appears: ' + ', '.join(new))
        if gone:
            bits.append('no longer: ' + ', '.join(gone))
        if ra and rb and ra != rb:
            bits.append(f'main relation: {ra} -> {rb}')
        if bits:
            lines.append(f'Scene {i} -> Scene {i + 1} (at {bounds[i][0]}s): ' + '; '.join(bits) + '.')
    return 'Changes between scenes:\n' + ('\n'.join(lines) if lines else 'none.')


# ---------------------------------------------------------------- 5 verified triples
def verified_captions(caps, image, text, drop=VERIFY_DROP):
    """Drop the seconds whose image-text cosine is in the lowest `drop` of the clip."""
    x = image / np.linalg.norm(image, axis=1, keepdims=True)
    z = text / np.linalg.norm(text, axis=1, keepdims=True)
    sim = (x * z).sum(1)
    secs = sorted(caps)
    order = sorted(secs, key=lambda t: (sim[t], t))
    dropped = set(order[:int(round(drop * len(secs)))])
    return {t: caps[t] for t in secs if t not in dropped}, sorted(dropped)


# ---------------------------------------------------------------- 4 graph diffusion
def scene_word_counts(caps, bounds):
    out = []
    for a, b in bounds:
        c = Counter(us.norm(w) for t in range(a, b) if t in caps for w in us.words(caps[t])
                    if w not in lm.STOP and us.norm(w) not in lm.STOP and len(w) > 2)
        out.append(c)
    return out


def ppr_targets(question, caps, bounds, fallback, n=2, damping=PPR_DAMPING, iterations=PPR_ITERATIONS):
    counts = scene_word_counts(caps, bounds)
    words = sorted(set().union(*counts)) if counts else []
    index = {w: k for k, w in enumerate(words)}
    q = [w for w in lm.question_words(question) if w in index]
    k = len(bounds)
    if not q or k == 0:
        return sorted(fallback), dict(seeds=[], rule='fallback')
    m = len(words)
    size = k + m
    a = np.zeros((size, size))
    for i, c in enumerate(counts):
        for w, v in c.items():
            a[i, k + index[w]] += v
            a[k + index[w], i] += v
        if i + 1 < k:
            mean = max(sum(c.values()), 1) / max(len(c), 1)
            a[i, i + 1] += mean
            a[i + 1, i] += mean
    col = a.sum(0)
    col[col == 0] = 1
    p = a / col
    df = {w: sum(w in c for c in counts) for w in q}
    seed = np.zeros(size)
    for w in q:
        seed[k + index[w]] = 1.0 / df[w]
    seed /= seed.sum()
    r = seed.copy()
    for _ in range(iterations):
        r = (1 - damping) * seed + damping * p @ r
    score = r[:k]
    rank = sorted(range(k), key=lambda i: (-score[i], i not in fallback, i))
    return sorted(rank[:n]), dict(seeds=q, rule='ppr', scene_scores=[round(float(s), 6) for s in score])


# ---------------------------------------------------------------- 1 type look-up
def _wn():
    from nltk.corpus import wordnet as wn
    return wn


def _lemmas(wn, word, pos):
    out = {word}
    m = wn.morphy(word, pos)
    if m:
        out.add(m)
    return out


def type_closure(words, depth=TYPE_DEPTH):
    wn = _wn()
    out = set()
    for w in words:
        for pos in (wn.NOUN, wn.VERB):
            for l in _lemmas(wn, w, pos):
                for s in wn.synsets(l, pos):
                    frontier = {s}
                    out.add(s.name())
                    for _ in range(depth):
                        frontier = {h for f in frontier for h in f.hypernyms() + f.instance_hypernyms()}
                        out |= {h.name() for h in frontier}
                    for lem in s.lemmas():
                        out |= {d.synset().name() for d in lem.derivationally_related_forms()}
    return out


def question_senses(word, min_depth=TYPE_MIN_DEPTH):
    wn = _wn()
    out = set()
    for pos in (wn.NOUN, wn.VERB, wn.ADJ):
        for l in _lemmas(wn, word, pos):
            for s in wn.synsets(l, pos):
                if s.pos() in 'nv' and s.min_depth() < min_depth:
                    continue
                out.add(s.name())
                for lem in s.lemmas():
                    out |= {d.synset().name() for d in lem.derivationally_related_forms()}
    return out


def scene_vocab(caps, bounds):
    return [{us.norm(w) for t in range(a, b) if t in caps for w in us.words(caps[t])}
            | {w for t in range(a, b) if t in caps for w in us.words(caps[t])} for a, b in bounds]


def type_targets(question, caps, bounds, fallback, closures, n=2):
    vocab = scene_vocab(caps, bounds)
    q = lm.question_words(question)
    senses = {w: question_senses(w) for w in q}
    score, hits = [], []
    for v, c in zip(vocab, closures):
        exact = [w for w in q if w in v]
        typed = [w for w in q if w not in v and senses[w] & c]
        score.append(len(exact) + TYPE_WEIGHT * len(typed))
        hits.append(dict(exact=exact, typed=typed))
    if not any(score):
        return sorted(fallback), dict(rule='fallback', question_words=q)
    rank = sorted(range(len(bounds)), key=lambda i: (-score[i], i not in fallback, i))
    chosen = sorted(i for i in rank[:n] if score[i])
    return chosen, dict(rule='type', question_words=q, hits=[hits[i] for i in chosen],
                        typed_used=any(hits[i]['typed'] for i in chosen))


# ---------------------------------------------------------------- evaluation
def comparisons():
    return [('1_type', 'tyrelook_text', 'mrelook_text'), ('1_type', 'tyrelook_text', 'qonly+key'),
            ('2_entity_timeline', 'etl', 'lmem'), ('2_entity_timeline', 'etl+key', 'lmem+key'),
            ('2_entity_timeline', 'etl+key', 'qonly+key'),
            ('3_hierarchy', 'hier+key', 'lmem+key'), ('3_hierarchy', 'hier+key', 'qonly+key'),
            ('4_ppr', 'pprelook_text', 'mrelook_text'), ('4_ppr', 'pprelook_text', 'qonly+key'),
            ('5_verified', 'vmem', 'lmem'), ('5_verified', 'vmem+key', 'lmem+key'),
            ('5_verified', 'vmem+key', 'qonly+key'),
            ('6_event_graph', 'evg+key', 'lmem+key'), ('6_event_graph', 'evg+key', 'qonly+key'),
            ('ref', 'lmem+key', 'qonly+key'), ('ref', 'full+key', 'qonly+key')]


def evaluate(scores, gold, dev, rest, subsets=None):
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
