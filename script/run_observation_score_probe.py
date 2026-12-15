"""Scheme R pilot with ten-level contribution scores on the archived SCRIPT observations."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script_core import observation_scores as score
from script_core.config import digest
from script_core.q4_reader_replay import atomic_write as write, reader_input
from script_core.reader_calibration import paired

ENTRY = 'script/run_observation_score_probe.py'
VERSION = 'R-observation-score-0to9-v1'
ARMS = ('ranked', 'direct_first', 'uniform', 'all_kept')
FRACTION = 0.60
read, sha, now = base.read, base.sha, base.now


def prepare(out, parent, dev_count, rest_count):
    if out.exists() or not read(parent / 'report.json').get('complete'):
        raise ValueError('A new output directory and a complete reader replay are required')
    base.verify(parent)
    original = read(parent / 'cohorts.json')
    groups = {}
    for name, key, count in (('dev', 'original300', dev_count), ('rest', 'additional200', rest_count)):
        pool = original[key]
        if not 1 <= count <= len(pool):
            raise ValueError(f'Invalid number of questions for {name}')
        groups[name] = sorted(pool, key=lambda uid: hashlib.sha256(uid.encode()).digest())[:count]
    # Alternate the two cohorts so early published cases are also mixed.
    ids = [groups[name][i] for i in range(max(dev_count, rest_count))
           for name in ('dev', 'rest') if i < len(groups[name])]
    for uid in ids:
        source, case = parent / 'cases' / uid, out / 'cases' / uid
        archive = Path(read(source / 'binding.json')['parent_case']) / 'original_qa.json'
        paths = [source / 'question.json', archive]
        (case / 'arms').mkdir(parents=True)
        for path in paths:
            shutil.copyfile(path, case / path.name)
        for arm in ('kept_time', 'direct_only', 'question_only'):
            path = source / 'arms' / f'{arm}.json'
            shutil.copyfile(path, case / 'arms' / path.name)
            paths.append(path)
        kept = read(case / 'arms/kept_time.json')
        if reader_input(read(archive), kept['rows']) != kept['final_input']:
            raise ValueError(f'Archived reader prompt differs for {uid}')
        windows = score.windows(read(case / 'question.json')['question'], kept['rows'])
        for window in windows:
            score.schema(window)
        if Counter(o['source_id'] for w in windows for o in w['observations']) != Counter(
                r['source_id'] for r in kept['rows']):
            raise ValueError(f'Invalid score window coverage for {uid}')
        write(case / 'binding.json', {'parent_files': {str(p): sha(p) for p in paths}})
    gold = read(parent / 'evaluation_only.json')
    write(out / 'cohort.json', ids)
    write(out / 'cohorts.json', groups)
    write(out / 'evaluation_only.json', {uid: gold[uid] for uid in ids})
    write(out / 'archived_answers.json', {uid: read(parent / 'runs' / uid / 'kept_time.json')['selected_option']
                                         for uid in ids})
    shutil.copyfile(parent / 'qa_config.json', out / 'qa_config.json')
    write(out / 'experiment.json', dict(version=VERSION, created_at=now(), planned=len(ids), parent=str(parent),
        budget_fraction_of_evidence_tokens=FRACTION, arms=ARMS,
        selection='SHA-256 order within Dev and Rest, independent of answers',
        pool='same archived kept_time observations in all arms, literal text in chronological reader order',
        score='Qwen2.5-VL-7B, greedy 0 to 9, original question and SCRIPT local windows only',
        controls='archived direct labels first, or temporal uniform priority; all_kept reruns the archived input',
        evaluation='pilot on previously used public questions; no significance threshold or tuning'))
    runtime_files = [path for area in ('script', 'script_core') for path in (ROOT / area).rglob('*')
                     if path.is_file() and path.suffix in ('.py', '.cpp')]
    for path in runtime_files + [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    write(out / 'frozen_hashes.json', {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids)))
    return dict(questions=len(ids), dev=dev_count, rest=rest_count)


def judge(backend, uid, windows, synchronize, output):
    from script_core.o_batch_generation import generate_batch
    scope = dict(question_id=uid, condition='original_question_only')
    labels, token_counts, before = {}, Counter(), time.monotonic()
    for start in range(0, len(windows), 4):
        items = [dict(source_id=f'W{start + i}', scope=scope, request=w)
                 for i, w in enumerate(windows[start:start + 4])]
        backend.deadline = time.monotonic() + base.CALL_CAP_SECONDS
        backend.model_tokens = {}
        returned = generate_batch(backend, dict(scope=scope, operation=score.OPERATION, items=items))
        synchronize()
        write(output / f'{start:04d}.json',
              [dict(request=item['request'], source_id=row['source_id'], raw=row['raw'],
                    parse_error=row['parse_error'], usage=row['usage']) for item, row in zip(items, returned['items'])])
        for item, row in zip(items, returned['items'], strict=True):
            if row['source_id'] != item['source_id'] or row['request_hash'] != digest(item['request']):
                raise ValueError('Observation score request identity mismatch')
            if row['parse_error'] or not row['ended_normally']:
                raise ValueError(f'Invalid observation scores: {row["parse_error"]}')
            values = score.scores(item['request'], row['data'])
            if labels.keys() & values.keys():
                raise ValueError('Repeated scored observation')
            labels.update(values)
            token_counts.update(row['usage'])
    return labels, dict(seconds=time.monotonic() - before, **token_counts)


def score_gate(out, backend, synchronize):
    rows = [dict(source_id=f'S{i}', text=text, source_text=text, intervals=[[i, i + 1]])
            for i, text in enumerate(('The person cuts an onion with a knife.',
                                     'A clock on the wall is green.',
                                     'The person had placed the onion on the chopping board.'))]
    windows = score.windows('What tool is used to cut the onion?', rows)
    path = out / 'validation' / 'score_gate'
    first, _ = judge(backend, 'functional', windows, synchronize, path / 'first')
    again, _ = judge(backend, 'functional', windows, synchronize, path / 'again')
    passed = first == again and first['S0'] > first['S1']
    write(path / 'result.json', dict(passed=passed, scores=first, repeated_scores=again))
    if not passed:
        raise ValueError('Score gate failed to rank stated tool above an incidental detail consistently')


def work(out):
    from script_core.physical_cuda_pool import ensure, status
    base.verify(out)
    if (out / 'runs').exists():
        raise ValueError('Use a fresh run directory')
    cfg = read(out / 'qa_config.json')
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = cfg['models']['cuda_allocator_limit_mib'] * 1024**2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    details = backend.call('prepare_vlm', {})
    synchronize = torch.cuda.synchronize
    synchronize()
    write(out / 'setup.json', dict(at=now(), details=details, physical_pool=status(), pid=os.getpid()))
    base.functional_gate(out, backend, synchronize)
    score_gate(out, backend, synchronize)
    _, processor = backend.load('vlm')

    def count_tokens(final):
        messages = [dict(role='system', content=final['head']),
                    dict(role='user', content=final['prompts'][0])]
        return len(processor.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        case, folder = out / 'cases' / uid, out / 'runs' / uid
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
              planned=len(ids), stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
        q, original = read(case / 'question.json'), read(case / 'original_qa.json')
        kept = read(case / 'arms/kept_time.json')
        rows, final = kept['rows'], kept['final_input']
        direct = {r['source_id'] for r in read(case / 'arms/direct_only.json')['rows']}
        if not direct <= {r['source_id'] for r in rows}:
            raise ValueError('Archived direct labels leave the fixed source pool')
        empty = count_tokens(read(case / 'arms/question_only.json')['final_input'])
        full = count_tokens(final)
        budget = empty + int(FRACTION * (full - empty))
        labels, cost = judge(backend, uid, score.windows(q['question'], rows), synchronize, folder / 'windows')
        orders = dict(ranked=score.rank(rows, labels),
                      direct_first=score.rank(rows, {r['source_id']: r['source_id'] in direct for r in rows}),
                      uniform=list(score.temporal_priority(list(range(len(rows))))))
        cases = {arm: score.fit_budget(original, rows, order, budget, count_tokens) for arm, order in orders.items()}
        cases['all_kept'] = rows, final, full
        answers = {}
        for arm, (chosen, prompt, estimated_tokens) in cases.items():
            result = base.answer(backend, prompt, q['options'], synchronize)
            if result['input_tokens'] != estimated_tokens:
                raise ValueError('Reader used a different token count than the budget check')
            answers[arm] = dict(result, source_ids=[r['source_id'] for r in chosen])
        write(folder / 'result.json', dict(question_id=uid, complete=True, answers=answers, scores=labels,
                                          score_cost=cost, budget=budget, empty_tokens=empty))
        print(json.dumps(dict(completed=index + 1, question_id=uid, budget=budget, score_seconds=cost['seconds'])),
              flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(out):
    ids = read(out / 'cohort.json')
    gold, groups = read(out / 'evaluation_only.json'), read(out / 'cohorts.json')
    archived = read(out / 'archived_answers.json')
    results = {uid: read(path) for uid in ids if (path := out / 'runs' / uid / 'result.json').is_file()}
    n = len(results)
    value = dict(version=VERSION, updated_at=now(), planned=len(ids), completed=n, complete=n == len(ids))
    if n:
        predictions = {arm: {u: int(r['answers'][arm]['selected_option']) for u, r in results.items()} for arm in ARMS}
        value['paired'] = {}
        for name, group in {**groups, 'all': ids}.items():
            published = [u for u in group if u in results]
            if published:
                value['paired'][name] = {arm: paired(predictions['ranked'], predictions[arm], published, gold)
                                         for arm in ('direct_first', 'uniform', 'all_kept')}
        value['arms'] = {arm: dict(correct=sum(str(v) == str(gold[u]) for u, v in predictions[arm].items()),
            mean_tokens=sum(r['answers'][arm]['input_tokens'] for r in results.values()) / n,
            mean_rows=sum(len(r['answers'][arm]['source_ids']) for r in results.values()) / n) for arm in ARMS}
        value['all_kept_reproduced'] = sum(str(archived[u]) == str(predictions['all_kept'][u]) for u in results)
        value['score_histogram'] = dict(sorted(Counter(s for r in results.values() for s in r['scores'].values()).items()))
        value['mean_distinct_scores'] = sum(len(set(r['scores'].values())) for r in results.values()) / n
        value['mean_score_cost'] = {k: sum(r['score_cost'][k] for r in results.values()) / n
                                   for k in ('seconds', 'input_tokens', 'output_tokens')}
    write(out / 'report.json', value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify', 'work', 'supervise', 'report'))
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--parent', type=Path, default=ROOT / 'workdirs/Q4-reader-replay-500-20261112-r1')
    parser.add_argument('--dev-count', type=int, default=15)
    parser.add_argument('--rest-count', type=int, default=10)
    parser.add_argument('--gpu', choices=('0', '1', '2', '3'))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command == 'prepare':
        print(prepare(out, args.parent.resolve(), args.dev_count, args.rest_count))
    elif args.command == 'verify':
        base.verify(out)
        print('Verified frozen input files.')
    elif args.command == 'report':
        print(json.dumps(report(out), ensure_ascii=False))
    elif args.command == 'supervise':
        if args.gpu is None:
            parser.error('--gpu is required for supervise')
        base.supervise(out, args.gpu, entry=ENTRY, summarize=report)
    else:
        work(out)


if __name__ == '__main__':
    main()
