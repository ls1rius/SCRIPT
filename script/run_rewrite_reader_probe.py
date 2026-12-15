"""Rewritten question given to the reader directly, no evidence scoring.

Reuses the finished R-lavila-query-rewrite-v2 shards (their stored rq/rqo rewrites and reader inputs);
no rewrite is regenerated. The reader input is the replay's input with one line
"Search focus: <rewrite>" appended to the question field (the same string the scorer saw).
Arms (same Qwen2.5-VL-7B letter scorer, single forward):
  full / full_rq / full_rqo       all LaViLa rows (full180_time), original / +rq / +rqo
  qonly / qonly_rq / qonly_rqo    no observations (question_only), leak check of the rewrite itself
Primary (fixed before running): full_rq or full_rqo vs full on Rest-200, >= 4 more correct and exact McNemar p < .05.

  prepare   CPU. --parents <six rewrite shard roots>
  supervise --gpu 0123 (any one with room)
  report    CPU; gold labels are read only here.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_reader_calibration as calib
from script_core import frame_probe as fp
from script_core import query_rewrite as qr
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
VERSION = 'R-lavila-rewrite-reader-only-v1'
ENTRY = 'script/run_rewrite_reader_probe.py'
FRAME_PROBE = Path('/mnt/ssd2/hli/work/workdirs/VideoAgent/frame-probe-A-500-20261113-r1')
ARMS = ('full', 'full_rq', 'full_rqo', 'qonly', 'qonly_rq', 'qonly_rqo')
PRIMARY = 'full_rq or full_rqo vs full on Rest-200 (>= 4 more correct, exact McNemar p < .05)'


def with_focus(final, question, text):
    marker = f' Questions: {question} \n Options:'
    prompt = final['prompts'][0]
    if prompt.count(marker) != 1:
        raise ValueError('Question field not found exactly once')
    return dict(final, prompts=[prompt.replace(marker, f' Questions: {qr.scoring_question(question, text)} \n Options:')])


def prepare(out, parents):
    if out.exists():
        raise ValueError('Use a new directory')
    cases, seen = {}, {}
    for p in parents:
        for uid in read(p / 'cohort.json'):
            if (p / 'runs' / uid / 'result.json').exists():
                if uid in seen:
                    raise ValueError('Question published by two roots: ' + uid)
                seen[uid] = p
    order = [u for u in read(FRAME_PROBE / 'cohort.json') if u in seen]
    if len(order) != 500:
        raise ValueError(f'Expected 500 finished questions, found {len(order)}')
    (out / 'cases').mkdir(parents=True)
    hashes = {}
    for uid in order:
        p = seen[uid]
        case, result = p / 'cases' / uid, read(p / 'runs' / uid / 'result.json')
        q = read(case / 'question.json')
        pool = read(case / 'pool_input.json')['final_input']
        qonly = read(case / 'arms' / 'question_only.json')['final_input']
        finals = dict(full=pool, qonly=qonly)
        for name in ('rq', 'rqo'):
            text = result['rewrites'][name]
            finals['full_' + name] = with_focus(pool, q['question'], text)
            finals['qonly_' + name] = with_focus(qonly, q['question'], text)
        folder = out / 'cases' / uid
        (folder / 'arms').mkdir(parents=True)
        write(folder / 'inputs.json', dict(question_id=uid, parent=str(p), finals=finals,
                                           parent_full=result['full'], categories=read(case / 'binding.json')['categories']))
        write(folder / 'arms' / 'question_only.json', dict(final_input=qonly))   # head for the synthetic gates
        hashes[f'cases/{uid}/inputs.json'] = sha(folder / 'inputs.json')
    write(out / 'cohort.json', order)
    for name in ('qa_config.json',):
        write(out / name, read(parents[0] / name))
    hashes['qa_config.json'] = sha(out / 'qa_config.json')
    write(out / 'frozen_hashes.json', hashes)
    write(out / 'experiment.json', dict(version=VERSION, at=now(), parents=[str(p) for p in parents], arms=ARMS,
          primary=PRIMARY, rewrites_regenerated=False, gold_used_in_prepare=False,
          reader='letter scoring (renormalized log-probs of A..E) with the Q4 reader prompt'))
    return dict(planned=len(order))


def verify(out):
    for rel, expected in read(out / 'frozen_hashes.json').items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen file changed: ' + rel)


def work(out):
    verify(out)
    if (out / 'runs').exists():
        raise RuntimeError('Fresh worker refuses to repeat already attempted questions')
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
    write(out / 'setup.json', dict(at=now(), details=details, physical_pool=status(), pid=os.getpid()))
    base.functional_gate(out, backend, sync)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(out, scorer)
    ids = read(out / 'cohort.json')
    mismatch = 0
    for index, uid in enumerate(ids):
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
              planned=len(ids), stage_started_unix=time.time(), hard_allowance_seconds=600, pid=os.getpid()))
        inputs = read(out / 'cases' / uid / 'inputs.json')
        t0 = time.monotonic()
        value = {arm: scorer.letters_of(inputs['finals'][arm]) for arm in ARMS}
        sync()
        value['seconds'] = time.monotonic() - t0
        value['full_matches_parent'] = fp.argmax(value['full']['normalized']) == fp.argmax(inputs['parent_full']['normalized'])
        mismatch += not value['full_matches_parent']
        if index < 10 and not value['full_matches_parent']:
            raise RuntimeError('Control arm does not reproduce the parent full arm on ' + uid)
        value.update(question_id=uid, complete=True, at=now())
        folder = out / 'runs' / uid
        folder.mkdir(parents=True)
        write(folder / 'result.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, seconds=round(value['seconds'], 2), mismatch=mismatch)), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(out):
    ids = read(out / 'cohort.json')
    results = {u: read(out / 'runs' / u / 'result.json') for u in ids if (out / 'runs' / u / 'result.json').exists()}
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids), primary=PRIMARY)
    if results:
        gold = read(FRAME_PROBE / 'evaluation_only.json')
        cohorts = read(FRAME_PROBE / 'cohorts.json')
        done = [u for u in ids if u in results]
        groups = dict(all=done, dev=[u for u in cohorts['dev'] if u in results], rest=[u for u in cohorts['rest'] if u in results])
        cats = {u: read(out / 'cases' / u / 'inputs.json')['categories'] for u in done}
        for c, (name, _) in qr.CATEGORIES.items():
            groups['category:' + name] = [u for u in done if c in cats[u]]
        pred = {a: {u: fp.argmax(results[u][a]['normalized']) for u in done} for a in ARMS}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        pairs = [('full_rq', 'full'), ('full_rqo', 'full'), ('full_rqo', 'full_rq'),
                 ('qonly_rq', 'qonly'), ('qonly_rqo', 'qonly'), ('qonly_rqo', 'full')]
        value['paired'] = {f'{a}__vs__{b}': {g: fp.compare(pred[a], pred[b], us, gold) for g, us in groups.items()}
                           for a, b in pairs}
        value['full_matches_parent'] = sum(results[u]['full_matches_parent'] for u in done)
        mean = lambda xs: sum(xs) / len(xs)
        value['mean_tokens'] = {a: mean([results[u][a]['tokens'] for u in done]) for a in ARMS}
        value['mean_reader_seconds_all_arms'] = mean([results[u]['seconds'] for u in done])
    write(out / 'report.json', value)
    return value


def supervise(out, gpus):
    from script.gpu_queue import acquire
    verify(out)
    if (out / 'launch.json').exists():
        raise ValueError('Already launched; do not restart')
    policy = dict(preference=list(gpus), minimum_free_mib=base.ADMISSION_MIB, stable_observations=3)
    write(out / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, resource_policy=policy))
    update = lambda state, **v: write(out / 'queue_status.json', dict(at=now(), state=state, controller_pid=os.getpid(),
                                                                       planned=len(read(out / 'cohort.json')), **v))
    try:
        update('waiting_for_gpu')
        with acquire(policy, lambda x: update('waiting_for_gpu', **x)) as (lease, _):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease['uuid'], VIDEOAGENT_GPU_LEASE=lease['reservation_id'],
                       VIDEOAGENT_PHYSICAL_CUDA_POOL='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
            with (out / 'worker.log').open('x') as log:
                with base.owned_process([sys.executable, '-u', str(ROOT / ENTRY), 'work', '--out', str(out)],
                                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
                    started = time.time()
                    while child.poll() is None:
                        progress = read(out / 'progress.json') if (out / 'progress.json').exists() else None
                        if progress and progress['state'] != 'complete':
                            if time.time() - progress['stage_started_unix'] > progress['hard_allowance_seconds']:
                                raise TimeoutError('Hard watchdog exceeded')
                            update('running', gpu=lease, worker_pid=child.pid, progress=progress)
                        elif not progress and time.time() - started > 900:
                            raise TimeoutError('Loading/gates exceeded 900 seconds')
                        time.sleep(5)
                    if child.returncode:
                        raise RuntimeError(f'Worker exited {child.returncode}; see worker.log')
        update('complete', report={a: v['all'] for a, v in report(out)['correct'].items()})
    except BaseException as e:
        write(out / 'failure.json', dict(at=now(), error=repr(e)))
        update('failed', error=repr(e))
        raise


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare'); p.add_argument('--out', type=Path, required=True); p.add_argument('--parents', type=Path, nargs='+', required=True)
    for name in ('work', 'report'):
        s = sub.add_parser(name); s.add_argument('--out', type=Path, required=True)
    s = sub.add_parser('supervise'); s.add_argument('--out', type=Path, required=True); s.add_argument('--gpu', required=True)
    a = ap.parse_args()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(a.out, a.parents)))
    elif a.cmd == 'work':
        work(a.out)
    elif a.cmd == 'report':
        print(json.dumps({k: v for k, v in report(a.out).items() if k in ('completed', 'correct')}))
    else:
        supervise(a.out, list(a.gpu))


if __name__ == '__main__':
    main()
