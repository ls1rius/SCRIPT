"""Clean frame ablation on the 500 questions (method and comparisons in script_core/frame_clean.py).

Every text input is rebuilt from archived runs (frame probe, scheme R, scheme R+) and checked against
them before any model call; each is scored alone and with the frame probe's 16 uniform frames.

  prepare   CPU. Rebuild and check all inputs, freeze.
  supervise --shard i --shards n --gpu 0123   (shared-GPU admission, no automatic retry)
  report    CPU. Gold labels are read only here.
"""
import argparse
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_reader_calibration as calib
from script import run_frame_probe as probe
from script_core import frame_clean as fc
from script_core import observation_scores as score
from script_core.q4_reader_replay import atomic_write as write, reader_input

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_clean.py'
WORK = Path('/mnt/ssd2/hli/work/workdirs/VideoAgent')
FRAME_PROBE = WORK / 'frame-probe-A-500-20261113-r1'
R_ROOTS = 'R-lavila-rewrite-500-20261124-r?-s?'
RPLUS_ROOTS = 'Rplus-q4plus-score-500-20261125-r1-s?'
# file names kept compatible with the inherited gates (they read question_only.json / kept_time.json)
FILES = dict(qonly='question_only', full='full180_time', kept='kept_time')


def arm_file(case, arm):
    return case / 'arms' / (FILES.get(arm, arm) + '.json')


def owners(pattern):
    found = {}
    for r in sorted(WORK.glob(pattern)):
        for uid in read(r / 'cohort.json'):
            if (r / 'runs' / uid / 'result.json').exists():
                if uid in found:
                    raise ValueError('Question published by two roots: ' + uid)
                found[uid] = r
    return found


def rebuild(root, uid, count):
    """-> (pool final input, {selection: final input}, prior result, files used). Checks the archived choice."""
    case, prior = root / 'cases' / uid, read(root / 'runs' / uid / 'result.json')
    original, pool = read(case / 'original_qa.json'), read(case / 'pool_input.json')
    rows = pool['rows']
    finals = {}
    for name in fc.SELECTIONS:
        if name == 'uniform':
            priority = list(score.temporal_priority(list(range(len(rows)))))
            key = 'uniform'
        else:
            priority, key = score.rank(rows, prior['levels'][name]), 'ranked_' + name
        chosen, final, _ = score.fit_budget(original, rows, priority, prior['budget'], count)
        if [r['source_id'] for r in chosen] != prior['selected'][key]:
            raise ValueError(f'{root.name} {key} selection not reproduced for {uid}')
        if final != reader_input(original, chosen):
            raise ValueError(f'{root.name} {key} reader input not reproduced for {uid}')
        finals[name] = final
    files = [case / 'original_qa.json', case / 'pool_input.json', root / 'runs' / uid / 'result.json']
    return pool['final_input'], finals, prior, files


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    from transformers import AutoTokenizer
    ids = read(FRAME_PROBE / 'cohort.json')
    r_owner, rp_owner = owners(R_ROOTS), owners(RPLUS_ROOTS)
    if set(r_owner) != set(ids) or set(rp_owner) != set(ids):
        raise ValueError('R / R+ roots do not cover the 500 questions')
    cfg = read(FRAME_PROBE / 'qa_config.json')
    tok = AutoTokenizer.from_pretrained(cfg['models']['vlm'], local_files_only=True)
    count = lambda f: len(tok.apply_chat_template([dict(role='system', content=f['head']), dict(role='user',
                          content=f['prompts'][0])], tokenize=True, add_generation_prompt=True))
    out.mkdir(parents=True)
    tokens = {a: 0 for a in fc.TEXT_ARMS}
    for uid in ids:
        fp_case = FRAME_PROBE / 'cases' / uid
        qonly = read(fp_case / 'arms' / 'question_only.json')['final_input']
        kept = read(fp_case / 'arms' / 'kept_time.json')['final_input']
        full, r_finals, r_prior, r_files = rebuild(r_owner[uid], uid, count)
        kept_again, rp_finals, rp_prior, rp_files = rebuild(rp_owner[uid], uid, count)
        if kept_again != kept:
            raise ValueError('R+ pool is not the frame-probe kept_time input for ' + uid)
        for root in (r_owner[uid], rp_owner[uid]):
            if read(root / 'cases' / uid / 'arms' / 'question_only.json')['final_input'] != qonly:
                raise ValueError('question_only input differs for ' + uid)
        finals = dict(qonly=qonly, full=full, kept=kept, **{f'R_{k}': v for k, v in r_finals.items()},
                      **{f'Rp_{k}': v for k, v in rp_finals.items()})
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        shutil.copyfile(fp_case / 'question.json', case / 'question.json')
        shutil.copyfile(fp_case / 'frames.json', case / 'frames.json')
        for arm in fc.TEXT_ARMS:
            write(arm_file(case, arm), dict(arm=arm, final_input=finals[arm]))
            tokens[arm] += count(finals[arm])
        fp_scores = read(FRAME_PROBE / 'runs' / uid / 'scores.json')
        reference = {'kept': fp_scores['text']['normalized'], 'kept+F': fp_scores['text_frames']['normalized'],
                     'qonly+F': fp_scores['frames_only']['normalized'], 'full': r_prior['full']['normalized']}
        for p, prior in (('R', r_prior), ('Rp', rp_prior)):
            for name in fc.SELECTIONS:
                reference[f'{p}_{name}'] = prior[name if name == 'uniform' else 'ranked_' + name]['normalized']
        write(case / 'reference_scores.json', reference)
        used = [fp_case / 'question.json', fp_case / 'frames.json', fp_case / 'arms' / 'question_only.json',
                fp_case / 'arms' / 'kept_time.json', FRAME_PROBE / 'runs' / uid / 'scores.json'] + r_files + rp_files
        write(case / 'binding.json', dict(r_root=str(r_owner[uid]), rplus_root=str(rp_owner[uid]),
                                          parent_files={str(p): sha(p) for p in used}))
    write(out / 'cohort.json', ids)
    for name in ('cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(FRAME_PROBE / name, out / name)
    write(out / 'qa_config.json', cfg)
    probe_exp = read(FRAME_PROBE / 'experiment.json')
    write(out / 'experiment.json', dict(
        version=fc.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(fc.ARMS),
        sources=dict(frame_probe=str(FRAME_PROBE), r_roots=R_ROOTS, rplus_roots=RPLUS_ROOTS),
        frames=dict(probe_exp['frames'], same_as='frame-probe-A-v1 (same files, hashes checked)'),
        rebuild='R / R+ inputs rebuilt with observation_scores.fit_budget from archived levels and budgets; '
                'selected source ids and reader inputs checked equal to the archived runs',
        scoring='log-probs of " A".." E" after "prediction:", renormalized over five letters; text arms via the '
                'plain scorer, +F arms via the processor path with frames before the unchanged prompt',
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in fc.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300, all 500 also reported)',
        reproduction='argmax agreement with the archived scores for kept, kept+F, qonly+F, full, R_*, Rp_* '
                     '(reported; bf16 ties may flip a few)',
        mean_text_tokens={a: v / len(ids) for a, v in tokens.items()},
        cautions=['frame step (which/how many frames) is tested separately later',
                  'the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'rq/rqo rewrites were generated by the earlier R run; rqo saw the options'],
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
    return dict(questions=len(ids), mean_text_tokens={a: round(v / len(ids)) for a, v in tokens.items()})


def verify(out):
    for rel, expected in read(out / 'frozen_hashes.json').items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen file changed: ' + rel)


def work(out, shard, shards):
    verify(out)
    folder = out / 'shards' / f's{shard}'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat a shard')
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
    folder.mkdir(parents=True)
    write(folder / 'setup.json', dict(at=now(), physical_pool=status(), pid=os.getpid()))
    gate = folder / 'gate'
    (gate / 'cases').mkdir(parents=True)
    ids = read(out / 'cohort.json')
    shutil.copytree(out / 'cases' / ids[0], gate / 'cases' / ids[0])
    write(gate / 'cohort.json', [ids[0]])
    base.functional_gate(gate, backend, sync)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(gate, scorer)
    _, processor = backend.load('vlm')
    frame_scorer = probe.FrameScorer(scorer, processor)
    probe.frame_gate(gate, scorer, frame_scorer)
    mine = ids[shard::shards]
    for index, uid in enumerate(mine):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
              planned=len(mine), stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
        case = out / 'cases' / uid
        frames = read(case / 'frames.json')
        images = frame_scorer.images(frames)
        sync()
        t0 = time.monotonic()
        value = dict(question_id=uid)
        for arm in fc.TEXT_ARMS:
            final = read(arm_file(case, arm))['final_input']
            value[arm] = scorer.letters_of(final)
            value[arm + fc.FRAME_SUFFIX] = frame_scorer.letters(final, frames, images)
        sync()
        value.update(seconds=time.monotonic() - t0, complete=True, at=now(),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(shard=shard, completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(mine), planned=len(mine),
                                         pid=os.getpid()))


def supervise(out, shard, shards, gpus):
    from script.gpu_queue import acquire
    verify(out)
    control = out / 'control' / f's{shard}'
    if control.exists():
        raise ValueError('Already launched; do not restart')
    control.mkdir(parents=True)
    policy = dict(preference=list(gpus), minimum_free_mib=base.ADMISSION_MIB, stable_observations=3)
    write(control / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, resource_policy=policy))
    update = lambda state, **v: write(control / 'queue_status.json', dict(at=now(), state=state, controller_pid=os.getpid(), **v))
    progress_path = out / 'shards' / f's{shard}' / 'progress.json'
    try:
        update('waiting_for_gpu')
        with acquire(policy, lambda x: update('waiting_for_gpu', **x)) as (lease, _):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease['uuid'], VIDEOAGENT_GPU_LEASE=lease['reservation_id'],
                       VIDEOAGENT_PHYSICAL_CUDA_POOL='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
            with (control / 'worker.log').open('x') as log:
                child = subprocess.Popen([sys.executable, str(ROOT / ENTRY), 'work', '--out', str(out), '--shard',
                                          str(shard), '--shards', str(shards)], cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT)
                while child.poll() is None:
                    progress = read(progress_path) if progress_path.exists() else None
                    update('running', gpu=lease, worker_pid=child.pid, progress=progress)
                    if progress and progress.get('state') == 'running':
                        if time.time() - progress['stage_started_unix'] > progress['hard_allowance_seconds']:
                            child.kill()
                            raise RuntimeError('Question exceeded its hard allowance')
                    time.sleep(10)
                if child.returncode:
                    raise RuntimeError(f'Worker exited {child.returncode}; see worker.log')
        update('complete')
    except BaseException as e:
        write(control / 'failure.json', dict(at=now(), error=repr(e)))
        update('failed', error=repr(e))
        raise


def report(out):
    results = {}
    for f in out.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        if r['question_id'] in results:
            raise ValueError('Question done twice')
        results[r['question_id']] = r
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=fc.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: {a: results[u][a]['normalized'] for a in fc.ARMS} for u in ids}
        value.update(fc.evaluate(scores, gold, cohorts['dev'], cohorts['rest']))
    if results:
        agree, total = {}, 0
        for u, r in results.items():
            ref = read(out / 'cases' / u / 'reference_scores.json')
            total += 1
            for arm, prior in ref.items():
                agree[arm] = agree.get(arm, 0) + (fc.argmax(r[arm]['normalized']) == fc.argmax(prior))
        value['reproduction_argmax_agreement'] = dict(questions=total, **agree)
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in fc.ARMS}
        value['mean_seconds'] = sum(r['seconds'] for r in rs) / len(rs)
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('prepare').add_argument('--out', type=Path, required=True)
    sub.add_parser('report').add_argument('--out', type=Path, required=True)
    w = sub.add_parser('work')
    w.add_argument('--out', type=Path, required=True)
    w.add_argument('--shard', type=int, required=True); w.add_argument('--shards', type=int, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True)
    v.add_argument('--shard', type=int, default=0); v.add_argument('--shards', type=int, default=1)
    v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out), indent=1))
    elif a.cmd == 'work':
        work(out, a.shard, a.shards)
    elif a.cmd == 'supervise':
        supervise(out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
