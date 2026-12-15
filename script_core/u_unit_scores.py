"""0..9 contribution levels for literal units (scheme U literal spans, graded instead of keep/drop).

Units, windows and the subject/action/object dependency are exactly those of
`u_units` (scheme U-A). Only the label changes: the model gives every unit one
digit 0..9 with the same level definitions as the observation scores (scheme R),
reading the question (no options) and the bounded window. A threshold t keeps
units scored >= t; a sentence with no kept unit is removed.
"""
import json

from . import u_units as u
from .schemas import enum, record, validate_output

VERSION = 'U-literal-span-unit-scores-0to9-v1'
OPERATION = 'u_score'
DIGITS = tuple(str(i) for i in range(10))
THRESHOLDS = tuple(range(1, 10))

PROMPT = '''Each observation is one sentence split into literal units (subject, action, object, modifier).
A later reader must answer the question from the units that score high enough. Score EVERY unit ID.
First read all observations of the window together as one process. Then give each unit one digit for
its contribution to answering the question. Score the observed facts, including partial steps,
contrasting evidence and facts that matter only in combination with other units or observations.
0: unrelated. 1: incidental detail with at most a weak association.
2: same general setting or topic, but little bearing on the requested event.
3: weakly relevant clue about the requested event.
4: useful background on the same activity, actor or object.
5: contributes a relevant preparation, intermediate step, or result.
6: strong contextual link needed to interpret a requested step, state or relationship.
7: directly supplies part of the requested information.
8: explicit, strong evidence for or against a plausible answer.
9: decisive observation about the requested distinction.
A unit does not have to answer the whole question on its own to score highly. Do not guess a specific
answer first and score to match it. Negation, stated uncertainty and competing evidence can matter.
Context observations are shown for reference and are not scored. Premises of the question are not
observed facts. Return one digit string for every unit ID.'''


def requests(question, rows):
    return u.requests(question, rows)


def schema(request):
    u.validate_request(request)
    if 'reference' in request:
        raise ValueError('Unit scores read no reference descriptions')
    return record({x['id']: enum(list(DIGITS)) for o in request['observations'] for x in o['units']})


def messages(request):
    return [dict(role='system', content=PROMPT + '\nOutput: one digit per unit ID (the decoder enforces the IDs).'),
            dict(role='user', content=json.dumps(request, ensure_ascii=False))]


def validate_verdict(request, value):
    validate_output(value, schema(request))
    return {k: int(v) for k, v in value.items()}


def unit_scores(verdicts):
    """{source_id: [score per unit in unit order]} from the window verdicts."""
    return {o['source_id']: [v['verdict'][x['id']] for x in o['units']]
            for v in verdicts for o in v['request']['observations']}


def decide(rows, scores, threshold):
    """Same dependency rule as u_units.decide, with keep = score >= threshold."""
    labels = {}
    for row in rows:
        values = scores[row['source_id']]
        if any(not isinstance(x, int) or not 0 <= x <= 9 for x in values):
            raise ValueError('Invalid unit scores: ' + row['source_id'])
        labels[row['source_id']] = ['keep' if x >= threshold else 'drop' for x in values]
    return u.decide(rows, labels)


# ---------------------------------------------------------------------------
# v2: one forward pass per unit. Scoring all units of a window in one JSON made the
# model copy the first digit to every later unit (synthetic diagnostic 2026-11-24), so
# each unit is now asked separately and nothing earlier in the output can be copied.
# The window (question, all observations with units, context) is a shared prefix;
# the target unit ID is the only part that changes. No text is generated: the score
# is the argmax of the ten digit log-probabilities after ANSWER_PREFIX.

UNIT_VERSION = 'U-literal-span-unit-scores-0to9-per-unit-forward-v2'
UNIT_PROMPT = PROMPT.replace(
    'A later reader must answer the question from the units that score high enough. Score EVERY unit ID.',
    'A later reader must answer the question from the units that score high enough. Score ONLY the target unit\n'
    'named after the window; read the other units and observations for interpretation.').replace(
    'Then give each unit one digit for', 'Then give the target unit one digit for').replace(
    'Context observations are shown for reference and are not scored. Premises of the question are not\n'
    'observed facts. Return one digit string for every unit ID.',
    'Context observations are shown for reference. Premises of the question are not observed facts.\n'
    'Return {"score": "<digit>"} for the target unit.')
TARGET_LABEL = '\nTarget unit ID:'
ANSWER_PREFIX = '{"score": "'
MARK = '\u0000TARGET\u0000'


def unit_ids(request):
    schema(request)
    return [x['id'] for o in request['observations'] for x in o['units']]


def prompt_parts(tokenizer, request):
    """(prefix ids shared by the window, {unit id: suffix ids}, digit ids). Separately tokenized, concatenated."""
    content = json.dumps(request, ensure_ascii=False) + TARGET_LABEL + MARK
    text = tokenizer.apply_chat_template([dict(role='system', content=UNIT_PROMPT), dict(role='user', content=content)],
                                         tokenize=False, add_generation_prompt=True)
    if text.count(MARK) != 1:
        raise ValueError('Target marker must appear once')
    head, tail = text.split(MARK)
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    prefix = encode(head)
    suffixes = {uid: encode(' ' + uid + tail + ANSWER_PREFIX) for uid in unit_ids(request)}
    digits = []
    for d in DIGITS:
        full = encode(ANSWER_PREFIX + d)
        if full[:-1] != encode(ANSWER_PREFIX) or len(full) != len(encode(ANSWER_PREFIX)) + 1:
            raise ValueError('Digit is not one token after the answer prefix: ' + d)
        digits.append(full[-1])
    if len(set(digits)) != 10:
        raise ValueError('Digit tokens are not distinct')
    return prefix, suffixes, digits


def argmax_digit(logprobs):
    return max(range(10), key=lambda i: (logprobs[i], -i))


def score_window(model, tokenizer, request, limit, check_full=()):
    """Per-unit digit log-probabilities. The prefix KV cache is reused and cropped back after each unit.

    `check_full` lists unit IDs that are also scored by an uncached forward pass of the
    same token ids, to measure the cache reuse difference (gate only)."""
    import torch
    prefix, suffixes, digits = prompt_parts(tokenizer, request)
    longest = len(prefix) + max(map(len, suffixes.values()))
    if longest > limit:
        raise ValueError('Unit score input exceeds configured capacity; no truncation')
    device = model.device
    positions = lambda a, b: torch.arange(a, b, device=device).view(1, 1, -1).expand(3, 1, -1)
    ids = torch.tensor([prefix], device=device)
    result, checks = {}, {}
    with torch.inference_mode():
        out = model(input_ids=ids, position_ids=positions(0, len(prefix)), cache_position=torch.arange(len(prefix), device=device),
                    use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        for uid, suffix in suffixes.items():
            n = len(prefix)
            step = model(input_ids=torch.tensor([suffix], device=device), past_key_values=cache, use_cache=True,
                         position_ids=positions(n, n + len(suffix)), cache_position=torch.arange(n, n + len(suffix), device=device),
                         logits_to_keep=1)
            logp = torch.log_softmax(step.logits[0, -1].float(), dim=-1)
            result[uid] = [float(logp[i]) for i in digits]
            cache.crop(n)
            if uid in check_full:
                full = torch.tensor([prefix + suffix], device=device)
                again = model(input_ids=full, position_ids=positions(0, full.shape[1]),
                              cache_position=torch.arange(full.shape[1], device=device), use_cache=False, logits_to_keep=1)
                lp = torch.log_softmax(again.logits[0, -1].float(), dim=-1)
                checks[uid] = [float(lp[i]) for i in digits]
    return dict(logprobs=result, scores={k: argmax_digit(v) for k, v in result.items()},
                input_tokens=len(prefix) + sum(map(len, suffixes.values())), forwards=1 + len(suffixes), full_checks=checks)
