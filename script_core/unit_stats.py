"""Cross-sentence statistics over literal caption units (rule-based split of u_units; no model).

Earlier unit work only deleted parts of sentences. Here units are counted across the clip:
  support    how many rows of the clip share a row's object head (verb when it has no object).
             On the 500 questions a LaViLa object seen once is confirmed by the official narration
             15.6% of the time, one seen >= 10 times 71.5% (exact word match).
  summary    action / object / action-object counts over the clip and per 30 s segment, built
             only from objects with support >= SUMMARY_MIN_SUPPORT.
  checks     objects that appear in some but not all options and are located in the captions:
             concrete targets (what, which seconds) for a visual check.
"""
from collections import Counter
import re

from . import u_units

VERSION = 'unit-stats-v1'
SUMMARY_MIN_SUPPORT = 2
SEGMENT_SECONDS = 30
CLIP_SECONDS = 180
TOP = 12
END = '\n\n###\n\n Questions:'
DETERMINERS = {'a', 'an', 'the', 'his', 'her', 'their', 'some', 'this', 'that', 'its', 'two', 'three', 'one', 'c', 'of'}
NOT_OBJECT = {'closer', 'down', 'aside', 'up', 'around', 'away', 'back', 'forward', 'out', 'off', 'over', 'there',
              'here', 'left', 'right', 'together', 'apart', 'again'}      # adverbs the rule split leaves in object position
GENERIC = {'hand', 'thing', 'item', 'object', 'it', 'them', 'something', 'one', 'video', 'c', 'person', 'man', 'woman'}


def words(text):
    return re.findall(r'[a-z]+', text.lower())


def norm(word):
    return word[:-1] if len(word) > 3 and word.endswith('s') and not word.endswith('ss') else word


def head(text):
    kept = [w for w in words(text) if w not in DETERMINERS]
    return norm(kept[-1]) if kept else None


def row_units(row):
    """-> dict(verb, object): first action word and head noun of the first object unit (None if absent)."""
    verb = obj = None
    try:
        spans = u_units.split(row['text'])
    except Exception:
        spans = []
    for kind, a, b in spans:
        piece = row['text'][a:b]
        if kind == 'action' and verb is None and words(piece):
            verb = words(piece)[0]
        if kind == 'object' and obj is None and head(piece) not in NOT_OBJECT:
            obj = head(piece)
    return dict(verb=verb, object=obj)


def support(rows):
    """{source_id: rows of the clip sharing its object head (its verb when it has no object; else 1)}."""
    units = {r['source_id']: row_units(r) for r in rows}
    objects = Counter(u['object'] for u in units.values() if u['object'])
    verbs = Counter(u['verb'] for u in units.values() if u['verb'])
    return {sid: (objects[u['object']] if u['object'] else verbs[u['verb']] if u['verb'] else 1)
            for sid, u in units.items()}


def singleton_ids(rows):
    units = {r['source_id']: row_units(r) for r in rows}
    objects = Counter(u['object'] for u in units.values() if u['object'])
    return [sid for sid, u in units.items() if u['object'] and objects[u['object']] == 1]


def _top(counter, n=TOP):
    return ', '.join(f'{k}×{v}' for k, v in sorted(counter.items(), key=lambda x: (-x[1], x[0]))[:n])


def summary_lines(rows):
    """Evidence lines summarizing counted units. Counts are caption rows, not event counts."""
    units = [(r, row_units(r)) for r in rows]
    objects = Counter(u['object'] for _, u in units if u['object'])
    ok = lambda u: u['object'] is None or objects[u['object']] >= SUMMARY_MIN_SUPPORT
    kept = [(r, u) for r, u in units if ok(u)]
    verbs = Counter(u['verb'] for _, u in kept if u['verb'])
    objs = Counter(u['object'] for _, u in kept if u['object'])
    pairs = Counter(f"{u['verb']} {u['object']}" for _, u in kept if u['verb'] and u['object'])
    if not pairs and not verbs:
        return []
    lines = ['SUMMARY "Counts of caption rows over the whole clip (objects named at least twice; counts are '
             f'captions, not events). Actions: {_top(verbs)}. Objects: {_top(objs)}. Action-object: {_top(pairs)}."']
    for begin in range(0, CLIP_SECONDS, SEGMENT_SECONDS):
        seg = Counter(f"{u['verb']} {u['object']}" for r, u in kept if u['verb'] and u['object']
                      and begin <= r['intervals'][0][0] < begin + SEGMENT_SECONDS)
        if seg:
            lines.append(f'SUMMARY@[[{begin},{begin + SEGMENT_SECONDS}]] "Most frequent: {_top(seg, 4)}."')
    return lines


def with_lines(final, lines):
    """Reader input with extra evidence lines before the question block; nothing else changes."""
    if not lines:
        return final
    prompt = final['prompts'][0]
    j = prompt.index(END)
    return dict(final, prompts=[prompt[:j] + ''.join('\n' + x for x in lines) + prompt[j:]] + list(final['prompts'][1:]))


def option_checks(rows, options, limit=2, frames=8):
    """Objects named by some but not all options and located in the captions, least supported first.
    -> None or dict(objects=[{object, support, options, seconds}], seconds=[...frames], detail=str)."""
    located = {}
    for r in rows:
        obj = row_units(r)['object']
        if obj and obj not in GENERIC:
            located.setdefault(obj, []).append(r['intervals'][0][0])
    option_words = [{norm(w) for w in words(o)} for o in options]
    found = []
    for obj, seconds in located.items():
        named = [i for i, s in enumerate(option_words) if obj in s]
        if 0 < len(named) < len(options):
            found.append(dict(object=obj, support=len(seconds), options=named, seconds=sorted(seconds)))
    if not found:
        return None
    found = sorted(found, key=lambda x: (x['support'], x['object']))[:limit]
    per = frames // len(found)
    picked = []
    for f in found:
        s = f['seconds']
        picked += [s[int((i + 0.5) * len(s) / per)] for i in range(per)] if len(s) >= per else s
    picked = sorted(set(picked))
    pad = 1
    while len(picked) < frames and pad < CLIP_SECONDS:      # widen around the located seconds
        for t in list(picked):
            for x in (t - pad, t + pad):
                if 0 <= x < CLIP_SECONDS and x not in picked and len(picked) < frames:
                    picked.append(x)
        picked = sorted(picked)
        pad += 1
    names = ' or '.join(f"a {f['object']}" for f in found) if len(found) > 1 else f"a {found[0]['object']}"
    detail = f'Is {names} visible in these frames, and what is C doing with it?'
    return dict(objects=found, seconds=picked[:frames], detail=detail)
