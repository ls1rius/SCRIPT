"""Scheme W-L: scheme W with the scene memory built from LaViLa captions instead of Qwen-written text.

Everything about scenes is taken unchanged from scheme W (same online segmentation, keyframes, online
uniform storage, target / control scenes and their re-look seconds). Only the text changes:
  memory    per scene, from the LaViLa caption of each second inside it (no model): rule-split units
            (unit_stats.row_units: first action word + head noun of the first object). Entities = object
            heads; relations = "C <verb> <object>" with caption-row counts. Only objects named at least
            SUPPORT times over the clip are kept (on the 500 questions a LaViLa object seen once is confirmed
            by the official narration 15.6% of the time, >= 10 times 71.5%). Question-free.
  look-up   at query time the full LaViLa caption lines of the target scenes are added under those scenes
            (the "fill in" step: coarse memory -> detailed captions where the question points), optionally
            with the re-look frames of scheme W. Control: the same on scheme W's random scenes.
  reuse     a later question on the same clip reads the memory with the lines looked up for earlier ones.
Gold labels are read only in `evaluate`.
"""
from collections import Counter
import json
import re

from . import unit_stats as us
from . import u_units
from .frame_clean import paired, helps
from .reader_calibration import argmax
from .scene_memory import margin, EMPTY_TEXT

VERSION = 'scheme-WL-lavila-scene-memory-v1'
SUPPORT = 2
MAX_ENTITIES = 8
MAX_RELATIONS = 6
HEADER = 'Scene memory (built from frame captions while the video streamed, before the question):\n'
LINE = re.compile(r'^(\S+)@(\[\[.*?\]\]) "(.*)"\s*$')

ARMS = ('qonly', 'full', 'qonly+uniform16', 'full+uniform16', 'qonly+key', 'qonly+online_uniform',
        'full+key', 'full+online_uniform',
        'lmem', 'lmem+key', 'lmem+online_uniform',
        'lrelook_text', 'lrelook', 'lrelook_frames', 'lcontrol_text', 'lcontrol')
REUSE_ARM = 'reuse'

# ---------------------------------------------------------------- v2: every object, tool and place
VERSION2 = 'scheme-WL2-lavila-scene-memory-all-objects-v2'
MAX_ENTITIES2 = 12
MAX_RELATIONS2 = 8
SKIP_PREPS = {'while', 'for', 'after', 'before'}         # clauses, not a place or tool
ARMS2 = ARMS + ('mrelook_text', 'mrelook')
STOP = set(us.DETERMINERS) | us.GENERIC | {
    'what', 'which', 'how', 'why', 'who', 'when', 'where', 'does', 'did', 'do', 'is', 'are', 'was', 'were', 'be',
    'and', 'or', 'in', 'on', 'to', 'for', 'with', 'from', 'by', 'at', 'as', 'into', 'about', 'between', 'during',
    'throughout', 'video', 'overall', 'primary', 'main', 'purpose', 'objective', 'goal', 'action', 'actions', 'task',
    'tasks', 'performed', 'perform', 'activity', 'activities', 'key', 'most', 'significant', 'important', 'describe',
    'summarize', 'explain', 'identify', 'consider', 'considering', 'based', 'could', 'would', 'can', 'his', 'her',
    'they', 'them', 'their', 'process', 'interaction', 'interactions', 'role', 'way', 'ways', 'there', 'these',
    'those', 'any', 'all', 'each', 'other', 'different', 'use', 'used', 'using', 'deduce', 'infer', 'into', 'its',
    'than', 'then', 'also', 'such', 'while', 'whole', 'entire', 'scene', 'focus', 'content', 'taking', 'account',
    'specific', 'certain', 'some', 'two', 'three', 'one', 'first', 'last', 'did', 'has', 'have', 'had', 'not'}


def _heads(text):
    """Head nouns of a phrase, coordinated parts split ("the onions and the meat" -> onion, meat)."""
    out = []
    for part in re.split(r'\band\b|,', text):
        h = us.head(part)
        if h and h not in us.NOT_OBJECT and h not in out:
            out.append(h)
    return out


def full_units(text):
    """-> dict(subject, verb, objects=[heads], mods=[(prep, head)]) from the rule split of u_units."""
    subject, verb, objects, mods = 'C', None, [], []
    try:
        spans = u_units.split(text)
    except Exception:
        return dict(subject=subject, verb=None, objects=[], mods=[])
    for kind, a, b in spans:
        piece = text[a:b].strip()
        w = us.words(piece)
        if kind == 'subject':
            code = re.findall(r'\b([A-Z])\b', piece)
            head = [x for x in w if x not in us.DETERMINERS]
            if not (w == ['c'] or not code or code[-1] == 'C'):
                subject = ' '.join(head[-2:-1] + [code[-1]]) if len(head) > 1 else code[-1]
        elif kind == 'action' and w and verb is None:
            verb = w[0]
        elif kind == 'object':
            objects += [h for h in _heads(piece) if h not in objects]
        elif kind == 'modifier' and w and w[0] not in SKIP_PREPS:
            for h in _heads(' '.join(w[1:])):
                mods.append((w[0], h))
    return dict(subject=subject, verb=verb, objects=objects, mods=mods)


def build_memory_v2(caps, bounds, support=SUPPORT):
    u = {t: full_units(x) for t, x in caps.items()}
    clip = Counter(n for v in u.values() for n in v['objects'] + [h for _, h in v['mods']])
    ok = lambda n: clip[n] >= support
    scenes = []
    for a, b in bounds:
        ents, rels, first = Counter(), Counter(), {}
        for t in [t for t in range(a, b) if t in u]:
            v = u[t]
            objs = [n for n in v['objects'] if ok(n)]
            if v['objects'] and not objs:
                continue                      # main object unconfirmed: drop the unit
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
        scenes.append(dict(
            entities=[e for e, _ in sorted(ents.items(), key=lambda x: (-x[1], first[x[0]], x[0]))][:MAX_ENTITIES2],
            relations=[[r, n] for r, n in sorted(rels.items(), key=lambda x: (-x[1], first[x[0]], x[0]))][:MAX_RELATIONS2]))
    return scenes


def question_words(question):
    return sorted({us.norm(w) for w in us.words(question) if len(w) > 2 and w not in STOP and us.norm(w) not in STOP})


def scene_vocabulary(scene):
    words = set(us.norm(e) for e in scene['entities'])
    for r, _ in scene['relations']:
        words |= {us.norm(w) for w in us.words(r) if w not in STOP}
    return words


def memory_targets(question, scenes, clip_targets, caps=None, bounds=None, n=2):
    """Coarse-to-fine look-up (question words only, no options).
    level 1: question words found in the coarse scene memory (entities / relations);
    level 2: words not found there are searched in the raw caption lines of every scene;
    level 3: nothing found -> scheme W CLIP targets.
    Ranking: number of matched words (coarse + raw), ties: CLIP targets first, then time."""
    q = question_words(question)
    coarse = [sorted(set(q) & scene_vocabulary(s)) for s in scenes]
    found = set().union(*map(set, coarse)) if coarse else set()
    missing = [w for w in q if w not in found]
    deep = [[] for _ in scenes]
    if missing and caps is not None:
        for i, (a, b) in enumerate(bounds):
            words = {us.norm(w) for t in range(a, b) if t in caps for w in us.words(caps[t])}
            deep[i] = sorted(set(missing) & words)
    score = [len(c) + len(d) for c, d in zip(coarse, deep)]
    info = dict(question_words=q, coarse_hits=coarse, raw_hits=deep,
                not_found=sorted(set(missing) - set().union(*map(set, deep))) if deep else missing)
    if not any(score):
        return sorted(clip_targets), dict(info, level=3)
    rank = sorted(range(len(scenes)), key=lambda i: (-score[i], i not in clip_targets, i))
    chosen = sorted(i for i in rank[:n] if score[i])
    level = 2 if any(deep[i] for i in chosen) else 1
    return chosen, dict(info, level=level)

def captions(full_final):
    """Archived full-caption reader input -> {second: text} (start second of every listed interval)."""
    out = {}
    for raw in full_final['prompts'][0].splitlines():
        m = LINE.match(raw.strip())
        if not m:
            continue
        for a, _ in json.loads(m.group(2)):
            if a in out:
                raise ValueError(f'second {a} listed twice')
            out[int(a)] = ' '.join(m.group(3).split())
    return out


def units(caps):
    return {t: us.row_units(dict(source_id=str(t), text=x)) for t, x in caps.items()}


def build_memory(caps, bounds, support=SUPPORT):
    """-> [dict(entities=[...], relations=[[text, count], ...])] per scene."""
    u = units(caps)
    clip = Counter(v['object'] for v in u.values() if v['object'])
    scenes = []
    for a, b in bounds:
        secs = [t for t in range(a, b) if t in u]
        ents, rels, first = Counter(), Counter(), {}
        for t in secs:
            v = u[t]
            obj = v['object'] if v['object'] and clip[v['object']] >= support else None
            if v['object'] and obj is None:
                continue                      # unconfirmed object: drop the unit
            if obj and obj not in us.GENERIC:
                ents[obj] += 1
            if v['verb']:
                r = f"C {v['verb']}" + (f' {obj}' if obj else '')
                rels[r] += 1
                first.setdefault(r, t)
        order = lambda c: sorted(c.items(), key=lambda x: (-x[1], first.get(x[0], 0), x[0]))
        scenes.append(dict(entities=[e for e, _ in order(ents)][:MAX_ENTITIES],
                           relations=[[r, n] for r, n in sorted(rels.items(),
                                      key=lambda x: (-x[1], first[x[0]], x[0]))][:MAX_RELATIONS]))
    return scenes


def render_scene(i, bound, scene, detail=()):
    a, b = bound
    parts = [f'Scene {i + 1} [{a}-{b}s]:']
    if scene['entities']:
        parts.append('Entities: ' + ', '.join(scene['entities']) + '.')
    if scene['relations']:
        parts.append('Relations: ' + '; '.join(r if n == 1 else f'{r} (x{n})' for r, n in scene['relations']) + '.')
    if len(parts) == 1:
        parts.append('no confirmed caption units.')
    line = ' '.join(parts)
    if detail:
        line += '\n  Captions of this scene (looked up for a question): ' + ' | '.join(detail)
    return line


def detail_lines(caps, bound):
    a, b = bound
    return [f'{t}s {caps[t]}' for t in range(a, b) if t in caps]


def render_memory(bounds, scenes, caps, looked=()):
    looked = set(looked)
    return '\n'.join(render_scene(i, bounds[i], scenes[i], detail_lines(caps, bounds[i]) if i in looked else ())
                     for i in range(len(bounds)))


def memory_input(question_only_final, text):
    prompt = question_only_final['prompts'][0]
    if prompt.count(EMPTY_TEXT) != 1:
        raise ValueError('question-only input does not contain the empty-evidence line exactly once')
    return dict(question_only_final, prompts=[prompt.replace(EMPTY_TEXT, HEADER + text)]
                + list(question_only_final['prompts'][1:]))


def comparisons(v2=False):
    extra = [('2_lookup', 'mrelook_text', 'lmem+key'), ('2_lookup', 'mrelook_text', 'lrelook_text'),
             ('2_lookup', 'mrelook_text', 'lcontrol_text'), ('2_lookup', 'mrelook', 'lcontrol'),
             ('2_lookup', 'mrelook', 'full+key')] if v2 else []
    return extra + [
        ('0_online_frames', 'qonly+key', 'qonly+uniform16'),
        ('0_online_frames', 'full+key', 'full+uniform16'),
        ('0_online_frames', 'full+online_uniform', 'full+uniform16'),
        ('1_memory', 'lmem', 'full'),
        ('1_memory', 'lmem', 'qonly'),
        ('1_memory', 'lmem+key', 'full+key'),
        ('1_memory', 'lmem+key', 'qonly+key'),
        ('1_memory', 'lmem+online_uniform', 'full+online_uniform'),
        ('1_memory', 'lmem+key', 'full+uniform16'),
        ('2_lookup', 'lrelook_text', 'lmem+key'),
        ('2_lookup', 'lrelook_text', 'lcontrol_text'),
        ('2_lookup', 'lrelook', 'lcontrol'),
        ('2_lookup', 'lrelook', 'lrelook_frames'),
        ('2_lookup', 'lrelook', 'full+key'),
        ('2_lookup', 'lrelook', 'full+uniform16'),
    ]


def selective(scores, ids, base, alt, tau):
    return {u: argmax(scores[u][alt] if margin(scores[u][base]) < tau else scores[u][base]) for u in ids}


def evaluate(scores, gold, dev, rest, repeat=None, v2=False):
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest)
    arms = ARMS2 if v2 else ARMS
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in arms}
    value = dict(version=VERSION2 if v2 else VERSION, correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in v)
                                              for g, v in groups.items()} for a in arms}, comparisons=[])
    for group, a, b in comparisons(v2):
        r = {g: paired(pred[a], pred[b], v, gold) for g, v in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    grid = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01)
    sel = {}
    for alt in ('lrelook_text', 'lcontrol_text') + (('mrelook_text',) if v2 else ()):
        best = max(grid, key=lambda t: (sum(selective(scores, dev, 'lmem+key', alt, t)[u] == int(gold[u])
                                            for u in dev), -t))
        p = selective(scores, ids, 'lmem+key', alt, best)
        sel[alt] = dict(threshold_chosen_on_dev=best,
                        looked_up={g: sum(margin(scores[u]['lmem+key']) < best for u in v) for g, v in groups.items()},
                        vs_lmem_key={g: paired(p, pred['lmem+key'], v, gold) for g, v in groups.items()}, pred=p)
        sel[alt]['helps_on_rest'] = helps(sel[alt]['vs_lmem_key']['rest'])
    sel['lrelook_text']['vs_selective_control'] = {
        g: paired(sel['lrelook_text']['pred'], sel['lcontrol_text']['pred'], v, gold) for g, v in groups.items()}
    for alt in sel:
        sel[alt].pop('pred')
    value['selective_lookup'] = sel
    if repeat:
        rp = {u: argmax(scores[u][REUSE_ARM]) for u in repeat}
        value['reuse'] = dict(questions=len(repeat), reuse_vs_lmem_key=paired(rp, pred['lmem+key'], repeat, gold),
                              reuse_vs_lrelook_text=paired(rp, pred['lrelook_text'], repeat, gold))
        if v2:
            value['reuse']['reuse_vs_mrelook_text'] = paired(rp, pred['mrelook_text'], repeat, gold)
    return value
