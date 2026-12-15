"""Unit statistics probes (script_core/unit_stats.py): support-based selection and aggregated summaries.

Pool: all LaViLa captions of the clip (scheme R's pool) or a Qwen caption pool (--qcap-roots/--qcap-arm).
No model selects anything; the same letter reader scores every arm. All reader inputs are built in prepare.
  full        all rows
  uniform     60% evidence-token budget, temporal-uniform priority (scheme R's control)
  sup_rank60  60% budget, rows with the best-supported object first (ties: temporal-uniform)
  sup_drop1   all rows except those whose object is named once in the clip
  rand_drop1  the same number of rows removed at random (seeded per question)
  sum_full    full + unit summary lines          sum_only   summary lines without captions
  sum_sup60   sup_rank60 + unit summary lines

  prepare --out DIR [--qcap-roots ... --qcap-arm qfull]     CPU
  supervise --out DIR --gpu 0123
  report --out DIR                                         CPU (gold only here)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_reader_calibration as calib
from script_core import frame_probe as fp
from script_core import observation_scores as score
from script_core import unit_stats as us
from script_core.q4_reader_replay import atomic_write as write, reader_input

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_unit_stats.py'
WORK = Path('/mnt/ssd2/hli/work/workdirs/VideoAgent')
REPLAY = WORK / 'Q4-reader-replay-500-20261112-r1'
FRAME_PROBE = WORK / 'frame-probe-A-500-20261113-r1'
R_PARENTS = [WORK / f'R-lavila-rewrite-500-20261124-r{a}-s{b}' for a in (1, 2) for b in (0, 1, 2)]
FRACTION = 0.60
ARMS = ('full', 'uniform', 'sup_rank60', 'sup_drop1', 'rand_drop1', 'sum_full', 'sum_only', 'sum_sup60')
PRIMARY = ('Rest-200, >= 4 more correct and exact McNemar p < .05 for: sup_rank60 vs uniform; sum_full vs full; '
           'sup_drop1 vs rand_drop1')


def prepare(out, qcap_roots=(), qcap_arm='qfull'):
    if out.exists():
        raise ValueError('Use a new directory')
    from transformers import AutoTokenizer
    base.verify(REPLAY)
    ids = read(FRAME_PROBE / 'cohort.json')
    cfg = read(REPLAY / 'qa_config.json')
    cfg['models'].update(cuda_allocator_limit_mib=base.POOL_MIB, cuda_physical_pool_mib=base.POOL_MIB)
    tok = AutoTokenizer.from_pretrained(cfg['models']['vlm'], local_files_only=True)
    count = lambda f: len(tok.apply_chat_template([dict(role='system', content=f['head']), dict(role='user',
                          content=f['prompts'][0])], tokenize=True, add_generation_prompt=True))
    qcap = {}
    for r in qcap_roots:
        for f in list(r.glob(f'runs/*/{qcap_arm}_input.json')) + list(r.glob(f'shards/s*/runs/*/{qcap_arm}_input.json')):
            qcap[f.parent.name] = f
    parents = {}
    if not qcap_roots:
        for p in R_PARENTS:
            for uid in read(p / 'cohort.json'):
                if (p / 'runs' / uid / 'result.json').exists():
                    parents[uid] = p
    out.mkdir(parents=True)
    stats = dict(rows=0, singletons=0, uniform_reproduced=0)
    for uid in ids:
        src = REPLAY / 'cases' / uid
        original = read(Path(read(src / 'binding.json')['parent_case']) / 'original_qa.json')
        pool = read(qcap[uid]) if qcap_roots else read(src / 'arms' / 'full180_time.json')
        rows = pool['rows']
        full = reader_input(original, rows)
        if full != pool['final_input']:
            raise ValueError('Pool input cannot be rebuilt: ' + uid)
        empty_final = reader_input(original, [])
        empty, total = count(empty_final), count(full)
        budget = empty + int(FRACTION * (total - empty))
        index = list(range(len(rows)))
        uniform = score.fit_budget(original, rows, list(score.temporal_priority(index)), budget, count)
        sup = us.support(rows)
        ranked = score.fit_budget(original, rows, score.rank(rows, sup), budget, count)
        single = set(us.singleton_ids(rows))
        drop1 = [r for r in rows if r['source_id'] not in single]
        seed = int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16)
        gone = set(random.Random(seed).sample([r['source_id'] for r in rows], len(single)))
        rand1 = [r for r in rows if r['source_id'] not in gone]
        lines = us.summary_lines(rows)
        finals = dict(full=full, uniform=uniform[1], sup_rank60=ranked[1], sup_drop1=reader_input(original, drop1),
                      rand_drop1=reader_input(original, rand1), sum_full=us.with_lines(full, lines),
                      sum_only=us.with_lines(empty_final, lines), sum_sup60=us.with_lines(ranked[1], lines))
        prior = None
        if uid in parents:
            p = read(parents[uid] / 'runs' / uid / 'result.json')
            if p['budget'] != budget:
                raise ValueError('Budget differs from scheme R for ' + uid)
            stats['uniform_reproduced'] += [r['source_id'] for r in uniform[0]] == p['selected']['uniform']
            prior = {a: p[a]['normalized'] for a in ('full', 'uniform', 'ranked_orig', 'ranked_rq', 'ranked_rqo')}
        stats['rows'] += len(rows)
        stats['singletons'] += len(single)
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        write(case / 'case.json', dict(question_id=uid, finals=finals, budget=budget, prior=prior, summary=lines,
              selected=dict(uniform=[r['source_id'] for r in uniform[0]], sup_rank60=[r['source_id'] for r in ranked[0]],
                            sup_drop1_removed=sorted(single), rand_drop1_removed=sorted(gone)),
              tokens={a: count(f) for a, f in finals.items()}))
        shutil.copyfile(src / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
    write(out / 'cohort.json', ids)
    for name in ('cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(FRAME_PROBE / name, out / name)
    write(out / 'qa_config.json', cfg)
    write(out / 'experiment.json', dict(
        version=us.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(ARMS), primary=PRIMARY,
        pool=(f'Qwen captions {qcap_arm} of {[str(r) for r in qcap_roots]}' if qcap_roots
              else 'all LaViLa captions (full180_time of the Q4 reader replay), as scheme R'),
        units='rule-based literal split (u_units.split); object = head noun of the first object unit; no model',
        support='rows of the clip sharing the object head (verb if no object)',
        summary=f'counts over objects with support >= {us.SUMMARY_MIN_SUPPORT}, whole clip and per {us.SEGMENT_SECONDS}s',
        budget_fraction=FRACTION, prepare_stats=stats,
        cautions=['an object named once can still be the decisive evidence',
                  'summary counts are caption rows, not events',
                  'the 500 questions were analysed before; diagnostic, not an unseen holdout'],
        resource=dict(admission_mib=base.ADMISSION_MIB, physical_pool_mib=base.POOL_MIB),
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), **stats)


def verify(out):
    for rel, expected in read(out / 'frozen_hashes.json').items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen file changed: ' + rel)


def work(out):
    verify(out)
    if (out / 'runs').exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'qa_config.json')
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024 ** 2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    backend.call('prepare_vlm', {})
    sync = torch.cuda.synchronize
    write(out / 'setup.json', dict(at=now(), physical_pool=status(), pid=os.getpid()))
    base.functional_gate(out, backend, sync)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(out, scorer)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index, planned=len(ids),
              stage_started_unix=time.time(), hard_allowance_seconds=600, pid=os.getpid()))
        case = read(out / 'cases' / uid / 'case.json')
        t0 = time.monotonic()
        value = dict(question_id=uid, **{a: scorer.letters_of(case['finals'][a]) for a in ARMS})
        sync()
        if case['prior']:
            value['full_reproduces_scheme_r'] = fp.argmax(value['full']['normalized']) == fp.argmax(case['prior']['full'])
        value.update(seconds=time.monotonic() - t0, complete=True, at=now())
        (out / 'runs' / uid).mkdir(parents=True)
        write(out / 'runs' / uid / 'result.json', value)
        if index % 25 == 0:
            print(json.dumps(dict(completed=index + 1, seconds=round(value['seconds'], 1))), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def supervise(out, gpus):
    from script.gpu_queue import acquire
    verify(out)
    control = out / 'control'
    if control.exists():
        raise ValueError('Already launched; do not restart')
    control.mkdir()
    policy = dict(preference=list(gpus), minimum_free_mib=base.ADMISSION_MIB, stable_observations=3)
    write(control / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, resource_policy=policy))
    update = lambda state, **v: write(out / 'queue_status.json', dict(at=now(), state=state, controller_pid=os.getpid(), **v))
    try:
        update('waiting_for_gpu')
        with acquire(policy, lambda x: update('waiting_for_gpu', **x)) as (lease, _):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease['uuid'], VIDEOAGENT_GPU_LEASE=lease['reservation_id'],
                       VIDEOAGENT_PHYSICAL_CUDA_POOL='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
            with (control / 'worker.log').open('x') as log:
                child = subprocess.Popen([sys.executable, str(ROOT / ENTRY), 'work', '--out', str(out)], cwd=ROOT,
                                         env=env, stdout=log, stderr=subprocess.STDOUT)
                while child.poll() is None:
                    progress = read(out / 'progress.json') if (out / 'progress.json').exists() else None
                    update('running', gpu=lease, worker_pid=child.pid, progress=progress)
                    time.sleep(10)
                if child.returncode:
                    raise RuntimeError(f'Worker exited {child.returncode}; see worker.log')
        report(out)
        update('complete')
    except BaseException as e:
        write(control / 'failure.json', dict(at=now(), error=repr(e)))
        update('failed', error=repr(e))
        raise


def report(out):
    ids = read(out / 'cohort.json')
    results = {u: read(out / 'runs' / u / 'result.json') for u in ids if (out / 'runs' / u / 'result.json').exists()}
    value = dict(updated_at=now(), version=us.VERSION, primary=PRIMARY, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if results:
        gold, cohorts = read(out / 'evaluation_only.json'), read(out / 'cohorts.json')
        done = [u for u in ids if u in results]
        groups = dict(all=done, dev=[u for u in cohorts['dev'] if u in results], rest=[u for u in cohorts['rest'] if u in results])
        pred = {a: {u: fp.argmax(results[u][a]['normalized']) for u in done} for a in ARMS}
        cases = {u: read(out / 'cases' / u / 'case.json') for u in done}
        if all(cases[u]['prior'] for u in done):
            for a in ('ranked_orig', 'ranked_rq', 'ranked_rqo'):
                pred['R_' + a] = {u: fp.argmax(cases[u]['prior'][a]) for u in done}
            value['full_reproduces_scheme_r'] = sum(results[u]['full_reproduces_scheme_r'] for u in done)
        value['correct'] = {a: {g: sum(p[u] == int(gold[u]) for u in us_) for g, us_ in groups.items()} for a, p in pred.items()}
        pairs = [('sup_rank60', 'uniform'), ('sup_rank60', 'full'), ('sup_drop1', 'rand_drop1'), ('sup_drop1', 'full'),
                 ('sum_full', 'full'), ('sum_only', 'full'), ('sum_sup60', 'sup_rank60'), ('sum_sup60', 'uniform')]
        if 'R_ranked_rq' in pred:
            pairs += [('sup_rank60', 'R_ranked_rq'), ('sum_full', 'R_ranked_rq')]
        value['paired'] = {f'{a}__vs__{b}': {g: fp.compare(pred[a], pred[b], us_, gold) for g, us_ in groups.items()}
                           for a, b in pairs}
        mean = lambda xs: sum(xs) / len(xs)
        value['mean_tokens'] = {a: mean([results[u][a]['tokens'] for u in done]) for a in ARMS}
        value['mean_removed_singleton_rows'] = mean([len(cases[u]['selected']['sup_drop1_removed']) for u in done])
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--qcap-roots', type=Path, nargs='*', default=[])
    p.add_argument('--qcap-arm', default='qfull')
    for name in ('work', 'report'):
        sub.add_parser(name).add_argument('--out', type=Path, required=True)
    s = sub.add_parser('supervise')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--gpu', required=True)
    a = ap.parse_args()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(a.out, a.qcap_roots, a.qcap_arm), indent=1))
    elif a.cmd == 'work':
        work(a.out)
    elif a.cmd == 'supervise':
        supervise(a.out, list(a.gpu))
    else:
        print(json.dumps(report(a.out), indent=1))


if __name__ == '__main__':
    main()
