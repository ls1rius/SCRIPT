"""Question-conditioned contribution scores for complete reader observations."""
from collections import defaultdict, deque
import json

from . import q_repair
from .q4_reader_replay import reader_input
from .schemas import enum, record, validate_output

OPERATION = 'observation_score'
DIGITS = tuple(str(i) for i in range(10))
PROMPT = """Score every target observation for its contribution to answering the question.
Read the time window and neighbors together. Score the observed facts, including partial
steps, contrasting evidence and facts that matter only in combination. Do not assume an answer
or treat the question as a source. Return a JSON object keyed by target source_id, with one
digit string for each target. Context observations are for interpretation only.
0: unrelated. 1: incidental detail with at most a weak association.
2: same general setting or topic, but little bearing on the requested event.
3: weakly relevant clue about the requested event.
4: useful background on the same activity, actor or object.
5: contributes a relevant preparation, intermediate step, or result.
6: strong contextual link needed to interpret a requested step, state or relationship.
7: directly supplies part of the requested information.
8: explicit, strong evidence for or against a plausible answer.
9: decisive observation about the requested distinction.
An observation does not have to answer the whole question on its own to score highly."""


def windows(question, rows):
    sources = [dict(id=row['source_id'], text=row['source_text'], source_intervals=row['intervals'])
               for row in rows]
    return q_repair.windows(question, sources)


def schema(request):
    q_repair.validate_request('q3_filter', request)
    return record({row['source_id']: enum(DIGITS) for row in request['observations']})


def messages(request):
    return [dict(role='system', content=PROMPT),
            dict(role='user', content=json.dumps(request, ensure_ascii=False))]


def scores(request, output):
    validate_output(output, schema(request))
    return {source: int(score) for source, score in output.items()}


def temporal_priority(indices):
    """Earlier prefixes spread across the available chronological indices."""
    intervals = deque([(0, len(indices))])
    while intervals:
        left, right = intervals.popleft()
        if left >= right:
            continue
        mid = (left + right) // 2
        yield indices[mid]
        intervals.extend(((left, mid), (mid + 1, right)))


def rank(rows, values):
    """Rank by score, breaking ties by the uniform control's temporal rule."""
    tiers = defaultdict(list)
    for i, row in enumerate(rows):
        tiers[values[row['source_id']]].append(i)
    return [i for score in sorted(tiers, reverse=True) for i in temporal_priority(tiers[score])]


def fit_budget(original, rows, order, budget, count_tokens):
    """Take a ranked prefix and restore chronological reading order."""
    left, right = 0, len(order) + 1
    selected, final = [], reader_input(original, [])
    tokens = count_tokens(final)
    if tokens > budget:
        raise ValueError('Budget smaller than the question-only input')
    while left + 1 < right:
        size = (left + right) // 2
        candidate = [rows[i] for i in sorted(order[:size])]
        prompt = reader_input(original, candidate)
        length = count_tokens(prompt)
        if length <= budget:
            left, selected, final, tokens = size, candidate, prompt, length
        else:
            right = size
    return selected, final, tokens
