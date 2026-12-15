"""Category-guided query rewriting before 0-9 evidence scoring, on the basic LaViLa captions.

Pool: all LaViLa captions of the 180 s clip (`full180_time` of the Q4 reader replay), unfiltered.
Per question:
  1. two rewrites with Qwen2.5-VL-7B (greedy, script_core/query_rewrite.py) that follow the
     requirements of the question's EgoSchema categories:
       rq   question only            rqo  question and all five options
  2. score every row 0..9 three times with the scheme R prompt and local windows:
       orig  original question       rq / rqo  original question + "Search focus: <rewrite>"
  3. reader input = highest levels first within 60% of the evidence tokens, read chronologically
Arms (same Qwen2.5-VL-7B letter scorer):
  full        all rows (letter scoring of the replay's full180 input)
  uniform     60% budget, temporal-uniform priority
  ranked_orig / ranked_rq / ranked_rqo   60% budget by the respective scores

  prepare   CPU. --parent <Q4 reader replay root> --shard i --shards n
  supervise One GPU lease (explicit --gpu), runs `work`.
  report    CPU. All shard roots; gold labels are read only here.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_reader_calibration as calib
from script import run_observation_score_probe as rprobe
from script_core import observation_scores as score
from script_core import query_rewrite as qr
from script_core import frame_probe as fp
from script_core.config import digest
from script_core.q4_reader_replay import atomic_write as write, reader_input

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_rewrite_score_probe.py'
VERSION = 'R-lavila-query-rewrite-v2'
def _work_dir():
    # Frozen runtime copies live at <workdirs>/<run>/runtime, where ROOT/'workdirs' does not exist.
    work = ROOT / 'workdirs'
    return work if work.exists() else ROOT.parent.parent


FRAME_PROBE = _work_dir() / 'frame-probe-A-500-20261113-r1'
FRACTION = 0.60
CONDITIONS = {'orig': 'original_question_only', 'rq': 'rewrite_question_only', 'rqo': 'rewrite_with_options'}
RANKED = tuple('ranked_' + n for n in CONDITIONS)
ARMS = ('full', 'uniform') + RANKED
ADMISSION_MIB, POOL_MIB = base.ADMISSION_MIB, base.POOL_MIB


def prepare(out, parent, shard, shards, exclude=(), pool_arm='full180_time', reuse_rewrites=(), version=VERSION,
            qcap_roots=(), qcap_arm='qcap'):
    qcap = {}
    for r in qcap_roots:          # Qwen2.5-VL captions written from the frames (question-agnostic)
        for f in list(r.glob(f'runs/*/{qcap_arm}_input.json')) + list(r.glob(f'shards/s*/runs/*/{qcap_arm}_input.json')):
            uid = f.parent.name
            if uid in qcap:
                raise ValueError('Question in two caption roots: ' + uid)
            qcap[uid] = f.parent
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(parent / 'report.json').get('complete'):
        raise ValueError('Parent reader replay is not complete')
    base.verify(parent)
    categories = qr.load_categories()
    everything = read(parent / 'cohort.json')
    ids = everything[shard::shards]
    done = {}
    for old in exclude:
        for uid in read(old / 'cohort.json'):
            p = old / 'runs' / uid / 'result.json'
            if p.exists() and read(p).get('complete'):
                done[uid] = str(old)
    interrupted = [u for old in exclude for u in read(old / 'cohort.json')
                   if u not in done and (old / 'runs' / u).exists()]
    ids = [u for u in ids if u not in done]
    if not ids:
        raise ValueError('Nothing left to run in this shard')
    out.mkdir(parents=True)
    for uid in ids:
        case, src = out / 'cases' / uid, parent / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        archive = Path(read(src / 'binding.json')['parent_case']) / 'original_qa.json'
        if qcap_roots:
            if uid not in qcap:
                raise ValueError('No Qwen captions for ' + uid)
            files = [src / 'question.json', archive, qcap[uid] / f'{qcap_arm}_input.json',
                     src / 'arms' / 'question_only.json', qcap[uid] / 'scores.json']
        else:
            files = [src / 'question.json', archive, src / 'arms' / f'{pool_arm}.json',
                     src / 'arms' / 'question_only.json', parent / 'runs' / uid / f'{pool_arm}.json']
        shutil.copyfile(files[0], case / 'question.json')
        shutil.copyfile(files[1], case / 'original_qa.json')
        shutil.copyfile(files[2], case / 'pool_input.json')
        shutil.copyfile(files[3], case / 'arms' / 'question_only.json')
        q, original, pool = read(case / 'question.json'), read(case / 'original_qa.json'), read(case / 'pool_input.json')
        if reader_input(original, pool['rows']) != pool['final_input']:
            raise ValueError('Pool reader input cannot be rebuilt: ' + uid)
        if not isinstance(q['options'], list) or len(q['options']) != 5:
            raise ValueError('Five options not found for ' + uid)
        windows = score.windows(q['question'], pool['rows'])
        for w in windows:
            score.schema(w)
        if Counter(o['source_id'] for w in windows for o in w['observations']) != Counter(
                r['source_id'] for r in pool['rows']):
            raise ValueError('Invalid score window coverage for ' + uid)
        requests = {}
        for name in ('rq', 'rqo'):
            value = qr.request(q['question'], categories[uid], q['options'] if name == 'rqo' else None)
            qr.validate_request(CONDITIONS[name], value)
            requests[name] = value
        write(case / 'rewrite_requests.json', requests)
        if reuse_rewrites:
            found = [r for r in reuse_rewrites if (r / 'runs' / uid / 'result.json').exists()]
            if len(found) != 1:
                raise ValueError(f'Rewrites of {uid} found in {len(found)} reuse roots')
            if read(found[0] / 'cases' / uid / 'rewrite_requests.json') != requests:
                raise ValueError('Reused rewrite requests differ for ' + uid)
            prior = read(found[0] / 'runs' / uid / 'result.json')
            write(case / 'reused_rewrites.json', dict(root=str(found[0]), rewrites={n: prior['rewrites'][n] for n in ('rq', 'rqo')},
                  cost={n: prior['cost'][n]['rewrite'] for n in ('rq', 'rqo')}))
        write(case / 'binding.json', dict(parent=str(parent), categories=categories[uid],
                                          replay_full180_answer=(str(fp.argmax(read(files[4])[qcap_arm]['normalized']))
                                                                 if qcap_roots else str(read(files[4])['selected_option'])),
                                          parent_files={str(f): sha(f) for f in files}))
    gold = read(parent / 'evaluation_only.json')
    write(out / 'cohort.json', ids)
    write(out / 'evaluation_only.json', {u: gold[u] for u in ids})
    cfg = read(parent / 'qa_config.json')
    cfg['models'].update(cuda_allocator_limit_mib=POOL_MIB, cuda_physical_pool_mib=POOL_MIB)
    write(out / 'qa_config.json', cfg)
    write(out / 'experiment.json', dict(
        version=version, created_at=now(), planned=len(ids), shard=shard, shards=shards, parent=str(parent),
        pool_arm=f'{qcap_arm} (Qwen captions)' if qcap_roots else pool_arm,
        qcap_roots=[str(r) for r in qcap_roots] or None, reused_rewrites_from=[str(r) for r in reuse_rewrites] or None,
        continuation=dict(excluded_roots=[str(o) for o in exclude], completed_elsewhere=len(
            [u for u in everything[shard::shards] if u in done]), interrupted_partial_redone=[u for u in interrupted if u in ids],
            note='Earlier roots keep their published results; partial runs of interrupted questions stay archived there '
                 'and are redone here from scratch. Method, prompts and budgets unchanged.') if exclude else None,
        pool=(f'Qwen2.5-VL captions, arm {qcap_arm} of {[str(r) for r in qcap_roots]}, chronological'
              if qcap_roots else 'all LaViLa captions of the clip (full180_time), unfiltered, literal text in chronological order'
              if pool_arm == 'full180_time' else f'reader replay arm {pool_arm} (literal rows, unchanged)'),
        rewrite=dict(module='script_core/query_rewrite.py', version=qr.VERSION, prompt=qr.PROMPT,
                     categories={k: v for k, v in qr.CATEGORIES.items()}, category_file=qr.CATEGORY_FILE,
                     variants={'rq': CONDITIONS['rq'], 'rqo': CONDITIONS['rqo']},
                     decoding='greedy JSON {"focus"}, <= 400 characters'),
        score=dict(module='script_core/observation_scores.py', prompt=score.PROMPT,
                   question_field='orig: original question; rq/rqo: original question + "\\nSearch focus: " + rewrite'),
        budget_fraction_of_evidence_tokens=FRACTION, arms=ARMS,
        reader='letter scoring (renormalized log-probs of A..E) with the Q4 reader prompt',
        primary='ranked_rq and ranked_rqo vs uniform on Rest-200 (>= 4 more correct, exact McNemar p < .05)',
        secondary='ranked_rq / ranked_rqo vs ranked_orig; ranked_orig vs uniform; per category; option-word leak of rq',
        cautions=['category labels come from the dataset release and are noisy (spot check: 2 of 5 mismatched)',
                  'rqo sees the options when choosing what to score; ranking may favour option-mentioned content',
                  'public labeled questions used repeatedly; diagnostic, not an unseen holdout'],
        resource=dict(admission_mib=ADMISSION_MIB, physical_pool_mib=POOL_MIB, maximum_model_workers=1),
        failure_policy='No automatic retry. Errors stop the run and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids),
                                          note='Not launched. Launch needs an explicit GPU choice.'))
    return dict(out=str(out), questions=len(ids))


def rewrite(backend, uid, condition, value, synchronize, path):
    from script_core.o_batch_generation import generate_batch
    scope = dict(question_id=uid, condition=condition)
    item = dict(source_id='R0', scope=scope, request=value)
    backend.deadline = time.monotonic() + base.CALL_CAP_SECONDS
    backend.model_tokens = {}
    before = time.monotonic()
    returned = generate_batch(backend, dict(scope=scope, operation=qr.OPERATION, items=[item]))
    synchronize()
    row = returned['items'][0]
    write(path, dict(request=value, raw=row['raw'], parse_error=row['parse_error'], usage=row['usage']))
    if row['request_hash'] != digest(value):
        raise ValueError('Rewrite request identity mismatch')
    if row['parse_error'] or not row['ended_normally']:
        raise ValueError(f'Invalid rewrite: {row["parse_error"]}')
    return qr.focus(row['data']), dict(seconds=time.monotonic() - before, **row['usage'])


def judge(backend, uid, condition, windows, synchronize, output):
    """Scheme R's judge with the rewrite condition in the batch scope."""
    from script_core.o_batch_generation import generate_batch
    scope = dict(question_id=uid, condition=condition)
    labels, tokens, before = {}, Counter(), time.monotonic()
    for start in range(0, len(windows), 4):
        items = [dict(source_id=f'W{start + i}', scope=scope, request=w) for i, w in enumerate(windows[start:start + 4])]
        backend.deadline = time.monotonic() + base.CALL_CAP_SECONDS
        backend.model_tokens = {}
        returned = generate_batch(backend, dict(scope=scope, operation=score.OPERATION, items=items))
        synchronize()
        write(output / f'{start:04d}.json', [dict(request=item['request'], source_id=row['source_id'], raw=row['raw'],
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
            tokens.update(row['usage'])
    return labels, dict(seconds=time.monotonic() - before, **tokens)


def rewrite_gate(out, backend, synchronize):
    question = 'What was the primary purpose of the cup of water in this video?'
    options = ['To drink from it.', 'To clean the paintbrush.', 'To water a plant.', 'To mix paint.', 'To cool tea.']
    path = out / 'validation' / 'rewrite_gate'
    result = {}
    for name in ('rq', 'rqo'):
        value = qr.request(question, [3], options if name == 'rqo' else None)
        first, _ = rewrite(backend, 'functional', CONDITIONS[name], value, synchronize, path / f'{name}_first.json')
        again, _ = rewrite(backend, 'functional', CONDITIONS[name], value, synchronize, path / f'{name}_again.json')
        result[name] = dict(first=first, again=again, repeated=first == again,
                            option_leak=qr.option_leak(question, options, first))
    passed = all(r['repeated'] for r in result.values())
    write(path / 'result.json', dict(passed=passed, **result))
    if not passed:
        raise ValueError('Rewrite gate: greedy rewrite is not repeatable')


def work(out):
    base.verify(out)
    if (out / 'runs').exists():
        raise RuntimeError('Fresh worker refuses to repeat or skip already attempted questions')
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'qa_config.json')
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024**2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    details = backend.call('prepare_vlm', {})
    sync = torch.cuda.synchronize
    sync()
    write(out / 'setup.json', dict(at=now(), details=details, physical_pool=status(), pid=os.getpid()))
    base.functional_gate(out, backend, sync)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(out, scorer)
    rprobe.score_gate(out, backend, sync)
    rewrite_gate(out, backend, sync)
    _, processor = backend.load('vlm')

    def count_tokens(final):
        messages = [dict(role='system', content=final['head']), dict(role='user', content=final['prompts'][0])]
        return len(processor.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, question_number=index + 1,
              completed=index, planned=len(ids), stage_started_unix=time.time(), hard_allowance_seconds=1800,
              pid=os.getpid()))
        case, folder = out / 'cases' / uid, out / 'runs' / uid
        q, original = read(case / 'question.json'), read(case / 'original_qa.json')
        pool = read(case / 'pool_input.json')
        rows, requests = pool['rows'], read(case / 'rewrite_requests.json')
        reused = read(case / 'reused_rewrites.json') if (case / 'reused_rewrites.json').exists() else None
        empty = count_tokens(read(case / 'arms' / 'question_only.json')['final_input'])
        full = count_tokens(pool['final_input'])
        budget = empty + int(FRACTION * (full - empty))
        value = dict(question_id=uid, budget=budget, empty_tokens=empty, full_tokens=full,
                     rewrites={}, levels={}, selected={}, cost={})
        finals = dict(full=pool['final_input'])
        uniform = score.fit_budget(original, rows, list(score.temporal_priority(list(range(len(rows))))), budget, count_tokens)
        finals['uniform'] = uniform[1]
        value['selected']['uniform'] = [r['source_id'] for r in uniform[0]]
        for name, condition in CONDITIONS.items():
            if name == 'orig':
                text, rewrite_cost, question = None, None, q['question']
            elif reused:
                text, rewrite_cost = reused['rewrites'][name], dict(reused_from=reused['root'], original_cost=reused['cost'][name])
                question = qr.scoring_question(q['question'], text)
            else:
                text, rewrite_cost = rewrite(backend, uid, condition, requests[name], sync, folder / f'rewrite_{name}.json')
                question = qr.scoring_question(q['question'], text)
            levels, score_cost = judge(backend, uid, condition, score.windows(question, rows), sync, folder / f'windows_{name}')
            if set(levels) != {r['source_id'] for r in rows}:
                raise ValueError('Scores do not cover the pool exactly')
            chosen = score.fit_budget(original, rows, score.rank(rows, levels), budget, count_tokens)
            finals['ranked_' + name] = chosen[1]
            value['rewrites'][name] = text
            value['levels'][name] = levels
            value['selected']['ranked_' + name] = [r['source_id'] for r in chosen[0]]
            value['cost'][name] = dict(rewrite=rewrite_cost, score=score_cost)
        sync()
        t0 = time.monotonic()
        for arm in ARMS:
            value[arm] = scorer.letters_of(finals[arm])
        sync()
        value['reader_seconds'] = time.monotonic() - t0
        replay = read(case / 'binding.json')['replay_full180_answer']
        value['full_matches_replay_generation'] = str(fp.argmax(value['full']['normalized'])) == replay
        for name in ('rq', 'rqo'):
            value[f'option_leak_{name}'] = qr.option_leak(q['question'], q['options'], value['rewrites'][name])
        value.update(complete=True, at=now())
        write(folder / 'result.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, rows=len(rows), seconds=round(sum(
            (c['rewrite'] or {}).get('seconds', 0) + c['score']['seconds'] for c in value['cost'].values()), 1))), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(*roots):
    roots = [Path(r) for r in roots]
    results, cats, planned = {}, {}, []
    for r in roots:
        for uid in read(r / 'cohort.json'):
            if uid not in planned:
                planned.append(uid)
            p = r / 'runs' / uid / 'result.json'
            if p.exists():
                if uid in results:
                    raise ValueError('Question published by two roots: ' + uid)
                results[uid] = read(p)
                cats[uid] = read(r / 'cases' / uid / 'binding.json')['categories']
    complete = len(results) == len(planned)
    value = dict(updated_at=now(), version=read(roots[0] / 'experiment.json').get('version', VERSION), planned=len(planned), completed=len(results), complete=complete,
                 merged_from=[str(r) for r in roots])
    if results:
        gold = read(FRAME_PROBE / 'evaluation_only.json')
        cohorts = read(FRAME_PROBE / 'cohorts.json')
        ids = [u for u in read(FRAME_PROBE / 'cohort.json') if u in results]
        groups = dict(all=ids, dev=[u for u in cohorts['dev'] if u in results],
                      rest=[u for u in cohorts['rest'] if u in results])
        for c, (name, _) in qr.CATEGORIES.items():
            groups['category:' + name] = [u for u in ids if c in cats[u]]
        pred = {a: {u: fp.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        pairs = [('ranked_rq', 'uniform'), ('ranked_rqo', 'uniform'), ('ranked_orig', 'uniform'),
                 ('ranked_rq', 'ranked_orig'), ('ranked_rqo', 'ranked_orig'), ('ranked_rqo', 'ranked_rq'),
                 ('uniform', 'full'), ('ranked_rqo', 'full')]
        value['paired'] = {f'{a}__vs__{b}': {g: fp.compare(pred[a], pred[b], us, gold) for g, us in groups.items()}
                           for a, b in pairs}
        value['full_matches_replay_generation'] = sum(results[u]['full_matches_replay_generation'] for u in ids)
        mean = lambda xs: sum(xs) / len(xs)
        value['mean_tokens'] = {a: mean([results[u][a]['tokens'] for u in ids]) for a in ARMS}
        value['option_leak'] = {n: dict(questions_with_leak=sum(results[u][f'option_leak_{n}']['count'] > 0 for u in ids),
                                        mean_words=mean([results[u][f'option_leak_{n}']['count'] for u in ids]))
                                for n in ('rq', 'rqo')}
        def overlap(arm):
            return mean([len(set(results[u]['selected'][arm]) & set(results[u]['selected']['ranked_orig']))
                         / max(1, len(results[u]['selected']['ranked_orig'])) for u in ids])
        value['selection_overlap_with_ranked_orig'] = {a: overlap(a) for a in ('ranked_rq', 'ranked_rqo', 'uniform')}
        value['level_histogram'] = {n: dict(sorted(Counter(s for u in ids for s in results[u]['levels'][n].values()).items()))
                                    for n in CONDITIONS}
        value['mean_cost_seconds'] = {n: dict(rewrite=mean([(results[u]['cost'][n]['rewrite'] or {}).get('seconds', 0)
                                                            for u in ids]),
                                              score=mean([results[u]['cost'][n]['score']['seconds'] for u in ids]))
                                      for n in CONDITIONS}
        value['primary'] = read(roots[0] / 'experiment.json')['primary']
    for r in roots:
        write(r / 'report.json', value)
    return dict(complete=complete, completed=len(results), planned=len(planned),
                correct={a: v['all'] for a, v in value.get('correct', {}).items()})


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    a.add_argument('--out', type=Path, required=True, nargs='+')
    a.add_argument('--parent', type=Path, default=ROOT / 'workdirs' / 'Q4-reader-replay-500-20261112-r1')
    a.add_argument('--shard', type=int, default=0)
    a.add_argument('--shards', type=int, default=1)
    a.add_argument('--gpu', help='supervise: one or more GPU indices, e.g. 2 or 0123 (any card with room)')
    a.add_argument('--exclude', type=Path, nargs='*', default=[],
                   help='prepare: earlier roots whose completed questions are skipped')
    a.add_argument('--pool-arm', default='full180_time', help='prepare: reader replay arm used as the row pool')
    a.add_argument('--reuse-rewrites', type=Path, nargs='*', default=[],
                   help='prepare: roots whose rq/rqo rewrites of the same requests are reused instead of regenerated')
    a.add_argument('--version', default=VERSION, help='prepare: version label recorded in experiment.json')
    a.add_argument('--qcap-roots', type=Path, nargs='*', default=[],
                   help='prepare: Qwen caption roots; their rows replace the pool')
    a.add_argument('--qcap-arm', default='qcap', help='prepare: caption pool file <arm>_input.json and scores key')
    x = a.parse_args()
    outs = [o.resolve() for o in x.out]
    if x.command == 'report':
        value = report(*outs)
    else:
        out = outs[0]
        if x.command == 'prepare':
            if not 0 <= x.shard < x.shards:
                a.error('need 0 <= shard < shards')
            value = prepare(out, x.parent.resolve(), x.shard, x.shards, [e.resolve() for e in x.exclude], x.pool_arm,
                                [r.resolve() for r in x.reuse_rewrites], x.version, [r.resolve() for r in x.qcap_roots],
                                x.qcap_arm)
        elif x.command == 'verify':
            base.verify(out)
            value = dict(verified=True)
        elif x.command == 'supervise':
            if not x.gpu or set(x.gpu) - set('0123'):
                a.error('supervise needs an explicit --gpu made of 0-3')
            value = base.supervise(out, list(dict.fromkeys(x.gpu)), entry=ENTRY, summarize=lambda o: report(o), admission_mib=ADMISSION_MIB)
        else:
            value = work(out)
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
