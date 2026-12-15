"""Unit-level retention: split each observation into literal units, judge every unit in a time window.

Splitting is rule-based and lossless: units are consecutive character spans of
the observation and their concatenation is the observation. No model writes
unit text, so no role can be invented or rebound. The model only labels unit
IDs keep/drop while reading the question and a bounded window of neighbors.
"""
import random
import re

from . import q_repair as v3
from .schemas import enum, record, validate_output

VERSION = 'U-literal-span-units-window-v1'
BATCH = 'u_independent_batch'
FILTER = 'u_filter'
LABELS = ('keep', 'drop')
SKELETON = ('subject', 'action', 'object')
# Words that start a modifier unit. "of" stays inside its noun phrase.
STARTERS = {'with', 'from', 'in', 'into', 'on', 'onto', 'to', 'at', 'under', 'over', 'by', 'using', 'towards',
            'toward', 'through', 'across', 'around', 'inside', 'outside', 'near', 'beside', 'behind', 'between',
            'against', 'along', 'above', 'below', 'off', 'while', 'for', 'after', 'before', 'upon', 'within'}
PARTICLES = {'up', 'down', 'on', 'off', 'out', 'in', 'over', 'around', 'away', 'back', 'at', 'for', 'to', 'through'}

PROMPT = '''Each observation is one sentence split into literal units (subject, action, object, modifier).
A later reader must answer the question from the kept units. Decide for EVERY unit ID whether to keep it.
First read all observations of the window together as one process. Then label each unit:
- keep: the unit contributes to understanding what the question asks about: a relevant participant,
  action, object, tool, material, place, manner, stage, result, or evidence against a possible answer.
  A unit may contribute only together with other observations; it need not answer anything alone.
- drop: the unit adds nothing for this question, such as an incidental detail or part of an unrelated event.
Judge contribution, not whether a unit alone answers the question. Do not guess a specific answer
first and filter to match it. Keep negation, stated uncertainty and competing evidence.
Dropping every unit of an observation removes that observation. Context observations are shown
for reference and are not labeled. Premises of the question are not observed facts.
Return only the label for every unit ID.'''


REFERENCE_PROMPT = '''Each observation is one sentence split into literal units (subject, action, object, modifier).
A later reader must answer the question from the kept units. You are also given reference
descriptions of the same time span. Decide for EVERY unit ID whether to keep it.
First read the observations and the reference descriptions of the window together. Then label each unit:
- keep: the unit is relevant to what the question asks about AND agrees with the reference
  descriptions: the same or a closely matching participant, action, object, tool, place or manner
  is described there for this time span. Paraphrases and more general wording count as agreeing.
- drop: the unit is irrelevant to the question, or it disagrees with the reference descriptions
  (a different object, action or place than the reference describes), or nothing in the
  reference descriptions supports it.
Judge each unit by both conditions. Do not guess a specific answer first and filter to match it.
Dropping every unit of an observation removes that observation. The reference descriptions and
context observations are not labeled, and the reader will not see the reference descriptions.
Premises of the question are not observed facts. Return only the label for every unit ID.'''
REFERENCE_MARGIN = 2   # seconds of reference shown before and after the target window


def split(text):
    """[(role, start, end)] covering text[first non-space:]; spans are contiguous and literal."""
    tokens = [(m.group(), m.start(), m.end()) for m in re.finditer(r'\S+', text)]
    if not tokens:
        raise ValueError('Empty observation')
    word = lambda i: re.sub(r'\W', '', tokens[i][0]).lower()
    # Subject: "C", or a short phrase ending in a one-letter participant code ("the man X").
    subject = 1
    if word(0) != 'c':
        for i in range(1, min(4, len(tokens))):
            if re.fullmatch(r'[A-Z]', re.sub(r'\W', '', tokens[i][0])):
                subject = i + 1
                break
    bounds = [('subject', 0, subject)]
    if subject < len(tokens):
        action = subject + 1
        if action < len(tokens) and word(action) in PARTICLES and (action + 1 == len(tokens) or word(action + 1) not in STARTERS):
            action += 1                      # "picks up", "turns on"
        bounds.append(('action', subject, action))
        start, role = action, 'object'
        for i in range(action, len(tokens) + 1):
            if i == len(tokens) or (word(i) in STARTERS and i > start):
                if i > start:
                    bounds.append((role, start, i))
                start, role = i, 'modifier'
    spans = [(role, tokens[a][1], tokens[b - 1][2]) for role, a, b in bounds]
    # Make spans contiguous: each unit owns the whitespace up to the next unit.
    result = [(role, begin, spans[k + 1][1] if k + 1 < len(spans) else len(text)) for k, (role, begin, _) in enumerate(spans)]
    if ''.join(text[a:b] for _, a, b in result) != text[tokens[0][1]:]:
        raise ValueError('Unit split is not lossless')
    return result


def units(row):
    """Units of one reader row (literal body text)."""
    text = row['text']
    return [dict(role=role, start=a, end=b, text=text[a:b].strip()) for role, a, b in split(text)]


def requests(question, sources, reference=None):
    """Time-ordered windows of reader rows (same rule as the sentence selector) with unit IDs.

    With `reference` rows, each window also carries the reference descriptions
    sampled within REFERENCE_MARGIN seconds of the window's targets.
    """
    result = []
    sources = [dict(id=row['source_id'], text=row['source_text'], source_intervals=row['intervals']) for row in sources]
    for window in v3.windows(question, sources):
        counter, observations = 0, []
        for item in window['observations']:
            parts = []
            for unit in units(item):
                parts.append(dict(id=f'u{counter}', role=unit['role'], text=unit['text']))
                counter += 1
            observations.append(dict(source_id=item['source_id'], intervals=item['intervals'], units=parts))
        request = dict(question=question, observations=observations, context=window['context'])
        if reference is not None:
            times = [a for o in observations for a, _ in o['intervals']]
            low, high = min(times) - REFERENCE_MARGIN, max(times) + REFERENCE_MARGIN
            request['reference'] = [dict(intervals=row['intervals'], text=row['text']) for row in reference
                                    if any(low <= a <= high for a, _ in row['intervals'])]
        result.append(request)
    return result


def validate_request(request):
    if set(request) - {'reference'} != {'question', 'observations', 'context'} or not request['question'].strip():
        raise ValueError('Unit filter reads the question, target observations and context only')
    if not 1 <= len(request['observations']) <= v3.WINDOW or len(request['context']) > 4:
        raise ValueError('Unit window must have 1..8 targets and at most four context observations')
    ids = [u['id'] for o in request['observations'] for u in o['units']]
    if not ids or len(ids) != len(set(ids)) or any(not u['text'] for o in request['observations'] for u in o['units']):
        raise ValueError('Invalid unit identities')
    if any(set(u) != {'id', 'role', 'text'} for o in request['observations'] for u in o['units']):
        raise ValueError('Unexpected unit fields')


def schema(request):
    validate_request(request)
    return record({u['id']: enum(list(LABELS)) for o in request['observations'] for u in o['units']})


def messages(request):
    import json
    typed = any('sentence' in o for o in request['observations'])
    prompt = TYPED_PROMPT if typed else REFERENCE_PROMPT if 'reference' in request else PROMPT
    return [dict(role='system', content=prompt + '\nOutput: one "keep" or "drop" per unit ID (the decoder enforces the IDs).'),
            dict(role='user', content=json.dumps(request, ensure_ascii=False))]


def validate_verdict(request, value):
    validate_output(value, schema(request))
    return value


def decide(rows, labels):
    """Final keep flags per row. labels[source_id] = model labels per unit, in unit order.

    A kept sentence stays readable: if any unit is kept, its subject, action and
    object are kept too (recorded as program overrides, not as model decisions).
    """
    result = {}
    for row in rows:
        parts, model = units(row), labels[row['source_id']]
        if len(model) != len(parts) or any(x not in LABELS for x in model):
            raise ValueError('Unit labels do not match the split: ' + row['source_id'])
        any_kept = 'keep' in model
        final = [any_kept and (x == 'keep' or p['role'] in SKELETON) for p, x in zip(parts, model)]
        result[row['source_id']] = dict(model=model, keep=final,
            overrides=sum(f and x == 'drop' for f, x in zip(final, model)))
    return result


def matched_random(rows, decisions, seed):
    """Same number of dropped sentences and dropped modifier units as `decisions`, chosen at random."""
    rng = random.Random(seed)
    ids = [row['source_id'] for row in rows]
    gone = set(rng.sample(ids, sum(not any(decisions[i]['keep']) for i in ids)))
    slots = [(row['source_id'], k) for row in rows if row['source_id'] not in gone
             for k, p in enumerate(units(row)) if p['role'] not in SKELETON]
    wanted = sum(not f for i in ids if any(decisions[i]['keep']) for f in decisions[i]['keep'])
    cut = set(rng.sample(slots, min(wanted, len(slots))))
    return {row['source_id']: dict(keep=[row['source_id'] not in gone and (row['source_id'], k) not in cut
                                         for k in range(len(units(row)))]) for row in rows}


def pruned_rows(rows, decisions):
    """Reader rows with dropped units omitted. Kept units keep their literal text and order."""
    result = []
    for row in rows:
        keep = decisions[row['source_id']]['keep']
        if not any(keep):
            continue
        text = ' '.join(p['text'] for p, f in zip(units(row), keep) if f)
        result.append(dict(source_id=row['source_id'], text=text, intervals=row['intervals'], source_text=text,
                           body_offset=0, original_text=row['text'], pruned=not all(keep)))
    return result


# ---------------------------------------------------------------------------
# Variant B: typed units extracted by the model (O/P style), judged in the same windows.
# The extractor reads only the source sentence (P extraction, no question/options).
# Units are the extracted typed values; the judge also sees the source sentence.

TYPED_VERSION = 'U-typed-extracted-units-window-v1'
TYPED_PROMPT = '''Each observation is one source sentence plus the typed units a separate extractor read
from it (subject, action, object, other roles of an action, or a whole attribute/state/relation record).
A later reader must answer the question from the kept units only; it will not see the source sentence.
Decide for EVERY unit ID whether to keep it.
First read all observations of the window together as one process. Then label each unit:
- keep: the unit contributes to understanding what the question asks about: a relevant participant,
  action, object, tool, material, place, manner, stage, result, or evidence against a possible answer.
  A unit may contribute only together with other observations; it need not answer anything alone.
- drop: the unit adds nothing for this question, such as an incidental detail or part of an unrelated event.
Judge contribution, not whether a unit alone answers the question. Do not guess a specific answer
first and filter to match it. Keep negation, stated uncertainty and competing evidence.
Dropping every unit of an observation removes that observation. Context observations are shown
for reference and are not labeled. Premises of the question are not observed facts.
Return only the label for every unit ID.'''
ROLE_NAMES = dict(actor='subject', verb='action', patient='object')
RECORDS = dict(
    attributes=lambda r: f"{r['entity']} {r['property']}: {r['value']}",
    states=lambda r: f"{r['entity']}: {r['description']}",
    relations=lambda r: f"{r['left']} {r['predicate']} {r['right']}",
    changes=lambda r: f"{r['entity']}: {r['before']} -> {r['after']}",
    results=lambda r: f"{r['entity']} {r['predicate']} {r['value']}",
    event_links=lambda r: f"{r['left_event']} {r['connector']} {r['right_event']}")


def typed_units(text, extracted):
    """Units from a normalized P extraction; None (invalid or unavailable) gives one sentence unit."""
    result = []
    if extracted is not None:
        for index, event in enumerate(extracted['actions']):
            values = dict(actor=event['actor'], verb=event['verb'], **event['roles'])
            for field, value in values.items():
                if value is not None and value.strip():
                    result.append(dict(role=ROLE_NAMES.get(field, field), text=value.strip(), group=f'a{index}'))
        for category, render in RECORDS.items():
            for index, item in enumerate(extracted[category]):
                result.append(dict(role=category[:-1] if category.endswith('s') else category,
                                   text=render(item).strip(), group=f'{category}{index}'))
    return result or [dict(role='sentence', text=text.strip(), group='s')]


def typed_requests(question, sources, unit_lists):
    """Same windows as the literal variant; observations carry the sentence and the typed units."""
    result = []
    by_id = {row['source_id']: row for row in sources}
    rows = [dict(id=row['source_id'], text=row['source_text'], source_intervals=row['intervals']) for row in sources]
    for window in v3.windows(question, rows):
        counter, observations = 0, []
        for item in window['observations']:
            parts = []
            for unit in unit_lists[item['source_id']]:
                parts.append(dict(id=f'u{counter}', role=unit['role'], text=unit['text']))
                counter += 1
            observations.append(dict(source_id=item['source_id'], intervals=item['intervals'],
                                     sentence=by_id[item['source_id']]['text'], units=parts))
        result.append(dict(question=question, observations=observations, context=window['context']))
    return result


def typed_decide(rows, unit_lists, labels):
    """Kept action groups keep their subject/action/object (program override, recorded)."""
    result = {}
    for row in rows:
        parts, model = unit_lists[row['source_id']], labels[row['source_id']]
        if len(model) != len(parts) or any(x not in LABELS for x in model):
            raise ValueError('Typed unit labels do not match: ' + row['source_id'])
        active = {p['group'] for p, x in zip(parts, model) if x == 'keep' and p['group'].startswith('a')}
        final = [x == 'keep' or (p['group'] in active and p['role'] in SKELETON) for p, x in zip(parts, model)]
        result[row['source_id']] = dict(model=model, keep=final,
            overrides=sum(f and x == 'drop' for f, x in zip(final, model)))
    return result


def typed_random(rows, unit_lists, decisions, seed):
    """Same number of dropped sentences and of dropped units within kept sentences, at random.

    Surviving sentences keep at least one unit.
    """
    rng = random.Random(seed)
    ids = [row['source_id'] for row in rows]
    gone = set(rng.sample(ids, sum(not any(decisions[i]['keep']) for i in ids)))
    alive = [i for i in ids if i not in gone]
    wanted = sum(not f for i in ids if any(decisions[i]['keep']) for f in decisions[i]['keep'])
    keep = {i: [i not in gone] * len(unit_lists[i]) for i in ids}
    slots = [(i, k) for i in alive for k in range(len(unit_lists[i]))]
    rng.shuffle(slots)
    for i, k in slots:
        if wanted == 0:
            break
        if sum(keep[i]) > 1:
            keep[i][k] = False
            wanted -= 1
    return {i: dict(keep=keep[i]) for i in ids}


def typed_render(text, units_, keep):
    """Reader text for kept units. Action groups read in source order; records stay whole."""
    lower, groups = text.lower(), {}
    for unit, flag in zip(units_, keep):
        if flag:
            groups.setdefault(unit['group'], []).append(unit)
    pieces = []
    for group, members in groups.items():
        if group.startswith('a'):
            members = sorted(members, key=lambda m: (lower.find(m['text'].lower()) % (len(lower) + 1)))
            pieces.append(' '.join(m['text'] for m in members))
        else:
            pieces.extend(m['text'] for m in members)
    return '; '.join(pieces)


def typed_rows(rows, unit_lists, decisions):
    result = []
    for row in rows:
        keep = decisions[row['source_id']]['keep']
        if not any(keep):
            continue
        text = typed_render(row['text'], unit_lists[row['source_id']], keep)
        result.append(dict(source_id=row['source_id'], text=text, intervals=row['intervals'], source_text=text,
                           body_offset=0, original_text=row['text'], pruned=not all(keep)))
    return result
