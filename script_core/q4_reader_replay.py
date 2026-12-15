"""Reader-only replay arms over completed Q4 evidence. No filtering model calls.

Every arm is a deterministic subset/reordering of literal source observations
already archived by a completed Q4 run. Text is never rewritten; the only
presentation change besides row choice is interval union in the dedup arm.
Gold labels are not an input to any arm.
"""
from copy import deepcopy
import math
import os
from pathlib import Path
import re

from . import q_evidence as q
from . import q_v4 as r

VERSION = 'Q4-reader-replay-v1'
READER_OPERATION = 'qplus_answer'   # compact SCRIPT reader, strict letter protocol

# name -> one-line meaning. Order is the per-question execution order.
ARMS = {
    'kept_all': 'Archived Q4+ reader input (kept rows, archived order); reproduction control',
    'kept_time': 'Same kept rows in chronological order; isolates row order',
    'source_time': 'Filter off: every navigated source (kept + excluded), chronological',
    'full180_time': 'All captions of the video (scene closure), chronological',
    'uniform_as_kept': 'Evenly spaced rows of full180_time, count matched to kept rows',
    'kept_dedup': 'Kept rows with normalized-identical texts merged (first text, union of intervals)',
    'direct_ctx2': 'Rows labeled direct + every 2nd context row (chronological stride)',
    'direct_ctx4': 'Rows labeled direct + every 4th context row',
    'direct_ctx8': 'Rows labeled direct + every 8th context row',
    'direct_only': 'Rows labeled direct only (may be empty)',
    'direct_witness': 'Rows labeled direct + rows cited by the final Q4 audit',
    'uniform_as_direct_ctx4': 'Evenly spaced rows of full180_time, count matched to direct_ctx4',
    'question_only': 'No observations; question and options only',
}
BASELINE = 'kept_time'   # paired reference for every chronological arm


def start(row):
    return min((a for a, b in row['intervals']), default=math.inf)


def chronological(rows):
    """Stable sort by first sampled second; ties keep archived order."""
    return [row for _, _, row in sorted((start(row), i, row) for i, row in enumerate(rows))]


def normalized(text):
    return re.sub(r'\W+', ' ', text.lower()).strip()


def final_labels(run):
    """Final per-source contribution labels of a completed Q4 case.

    The last stage re-filters every current source; reconsideration verdicts of
    that stage override. The result must reproduce the archived selection.
    """
    run = Path(run)
    last = run / 'stages' / str(max(int(p.name) for p in (run / 'stages').iterdir()))
    labels = {}
    for path in sorted((last / 'windows').iterdir(), key=lambda p: int(p.stem)):
        for sid, label in q_read(path)['verdict'].items():
            if sid in labels:
                raise ValueError('Duplicate filter target: ' + sid)
            labels[sid] = label
    if (last / 'reconsider').is_dir():
        for path in sorted((last / 'reconsider').iterdir(), key=lambda p: int(p.stem)):
            labels.update(q_read(path)['verdict'])
    return labels


def q_read(path):
    import json
    return json.loads(Path(path).read_text())


def closure(archive, sources):
    """All captions of the video using Q4's own source identities and merging."""
    current = sources
    while True:
        available = r.available_scenes(archive, current)
        if not available:
            break
        current = r.read_scene(archive, current, available[0]['id'])
    seen = {c for s in current for c in s.get('source_caption_ids', [])}
    if seen != {c['id'] for c in archive['captions']}:
        raise ValueError('Scene closure does not cover every caption')
    return current


def evenly_spaced(rows, count):
    if not 0 <= count <= len(rows):
        raise ValueError('Cannot sample more rows than exist')
    return [rows[int((i + 0.5) * len(rows) / count)] for i in range(count)]


def stride(rows, labels, step):
    context = [row['source_id'] for row in rows if labels[row['source_id']] == 'context']
    chosen = set(context[::step])
    return [row for row in rows if labels[row['source_id']] == 'direct' or row['source_id'] in chosen]


def dedup(rows):
    result, index = [], {}
    for row in rows:
        key = normalized(row['text'])
        if key in index:
            first = result[index[key]]
            first['intervals'] = sorted({tuple(x) for x in first['intervals'] + row['intervals']})
            first['intervals'] = [list(x) for x in first['intervals']]
            first['merged_source_ids'].append(row['source_id'])
        else:
            index[key] = len(result)
            result.append(dict(deepcopy(row), merged_source_ids=[row['source_id']]))
    return result


def build_arms(sources, selection, labels, archive, certificate):
    """Return {arm: rows}. Rows are q.observation records (literal body text)."""
    if set(labels) != {s['id'] for s in sources} or set(selection) != set(labels):
        raise ValueError('Labels/selection do not cover the sources')
    for sid, label in labels.items():
        if r.decision(label) != selection[sid]['decision']:
            raise ValueError('Final label does not reproduce the archived decision: ' + sid)
    kept = q.selected_observations(sources, selection)
    if any(labels[row['source_id']] not in ('direct', 'context') for row in kept):
        raise ValueError('Kept row without a keep label')
    kept_time = chronological(kept)
    full = chronological([q.observation(s) for s in closure(archive, sources)])
    witnesses = r.witness_ids(certificate) if certificate else set()
    arms = {
        'kept_all': kept,
        'kept_time': kept_time,
        'source_time': chronological([q.observation(s) for s in sources]),
        'full180_time': full,
        'uniform_as_kept': evenly_spaced(full, len(kept)),
        'kept_dedup': dedup(kept_time),
        'direct_ctx2': stride(kept_time, labels, 2),
        'direct_ctx4': stride(kept_time, labels, 4),
        'direct_ctx8': stride(kept_time, labels, 8),
        'direct_only': [row for row in kept_time if labels[row['source_id']] == 'direct'],
        'direct_witness': [row for row in kept_time
                           if labels[row['source_id']] == 'direct' or row['source_id'] in witnesses],
        'question_only': [],
    }
    arms['uniform_as_direct_ctx4'] = evenly_spaced(full, len(arms['direct_ctx4']))
    check_arms(arms)
    return {name: arms[name] for name in ARMS}


def check_arms(arms):
    ids = {name: [row['source_id'] for row in rows] for name, rows in arms.items()}
    if set(arms) != set(ARMS) or any(len(v) != len(set(v)) for v in ids.values()):
        raise ValueError('Unexpected arm set or repeated row')
    sets = {name: set(v) for name, v in ids.items()}
    chain = ['direct_only', 'direct_ctx8', 'direct_ctx4', 'direct_ctx2', 'kept_time', 'source_time', 'full180_time']
    if any(not sets[a] <= sets[b] for a, b in zip(chain, chain[1:])):
        raise ValueError('Nested arms are not nested')
    if sets['kept_all'] != sets['kept_time'] or not sets['direct_only'] <= sets['direct_witness'] <= sets['kept_time']:
        raise ValueError('Kept arms disagree')
    if not sets['kept_dedup'] <= sets['kept_time'] or not sets['uniform_as_kept'] <= sets['full180_time']:
        raise ValueError('Derived arm leaves its pool')
    for name, rows in arms.items():
        if name != 'kept_all' and [start(x) for x in rows] != sorted(start(x) for x in rows):
            raise ValueError('Arm is not chronological: ' + name)
        for row in rows:
            if row['source_text'][row['body_offset']:] != row['text']:
                raise ValueError('Observation text was rewritten')


def reader_input(original, rows):
    return q.final_input(original, rows, compact=True)


def exact_mcnemar(b, c):
    """Two-sided exact binomial p for discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summarize(results, ids, gold, reference, rows_meta):
    """results[uid][arm] -> answer record. Missing questions are pending, not wrong."""
    done = [u for u in ids if u in results and set(results[u]) >= set(ARMS)]
    report = dict(planned=len(ids), completed=len(done), complete=len(done) == len(ids), arms={})
    correct = {a: {u: str(results[u][a]['selected_option']) == str(gold[u]) for u in done} for a in ARMS}
    for arm in ARMS:
        n = len(done)
        row = dict(meaning=ARMS[arm], correct=sum(correct[arm].values()),
                   accuracy=sum(correct[arm].values()) / n if n else None)
        for key in ('rows', 'input_tokens'):
            row['mean_' + key] = sum(rows_meta[u][arm][key] for u in done) / n if n else None
        row['mean_answer_seconds'] = sum(results[u][arm]['seconds'] for u in done) / n if n else None
        row['empty_inputs'] = sum(rows_meta[u][arm]['rows'] == 0 for u in done)
        for base in (BASELINE, 'kept_all'):
            fixed = sum(correct[arm][u] and not correct[base][u] for u in done)
            lost = sum(correct[base][u] and not correct[arm][u] for u in done)
            row['vs_' + base] = dict(corrected=fixed, regressed=lost, p_exact_mcnemar=exact_mcnemar(fixed, lost),
                answers_changed=sum(results[u][arm]['selected_option'] != results[u][base]['selected_option'] for u in done))
        report['arms'][arm] = row
    report['control_reproduction'] = dict(
        same_as_archived=sum(str(results[u]['kept_all']['selected_option']) == str(reference[u]) for u in done),
        compared=len(done), meaning='kept_all answers versus archived Q4+ answers on identical input bytes')
    has_direct = [u for u in done if rows_meta[u]['direct_only']['rows'] > 0]
    report['questions_with_direct_rows'] = dict(count=len(has_direct), arms={
        a: sum(correct[a][u] for u in has_direct) for a in ARMS})
    return report


def atomic_write(path, value):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
