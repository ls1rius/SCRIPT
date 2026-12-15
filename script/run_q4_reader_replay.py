"""Freeze and run a reader-only replay over completed Q4 evidence.

Question answered: how much of the reader's input can be removed (or added)
before accuracy moves? Only final-reader calls are made. Filtering, auditing,
navigation and extraction are NOT repeated; their archived outputs are inputs.

  prepare   CPU only. Builds every arm's exact reader input and freezes it.
  verify    CPU only. Re-hash the frozen files.
  supervise Acquire one GPU lease and run `work`. Requires an explicit --gpu.
  report    CPU only. Gold labels are read here and nowhere else.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core import q4_reader_replay as core
from script_core.q4_reader_replay import atomic_write as write, ARMS

CALL_CAP_SECONDS = 150          # same per-call cap as the Q4 final reader
ADMISSION_MIB, POOL_MIB = 24576, 22528   # evaluation lease / physical pool convention
READER_FILES = ['script_core/q_evidence.py', 'script_core/m_generation.py', 'script_core/evidence_planner.py',
                'script_core/videotree_tools.py', 'script_core/generation_capacity.py', 'script_core/schemas.py',
                'script/controlled_memory_io.py', 'script/run_evidence_planner_experiment.py', 'model.py']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def now():
    return datetime.now(ZoneInfo('Asia/Singapore')).isoformat()


def prepare(out, parent):
    if out.exists():
        raise ValueError('Use a new replay directory')
    if read(parent / 'queue_status.json').get('state') != 'complete':
        raise ValueError('Parent Q4 run is not complete')
    from transformers import AutoTokenizer
    cfg = read(parent / 'qa_config.json')
    tokenizer = AutoTokenizer.from_pretrained(cfg['models']['vlm'], local_files_only=True)
    model_cfg = read(Path(cfg['models']['vlm']) / 'config.json')
    native = model_cfg.get('max_position_embeddings') or model_cfg.get('text_config', {}).get('max_position_embeddings')
    limit, reserve = cfg['models']['max_input_tokens'], cfg['models']['generation']['max_new_tokens']
    ids = read(parent / 'cohort.json')
    new200 = read(parent / 'new_case_ids.json')
    if len(ids) != 500 or len(set(ids)) != 500 or not set(new200) < set(ids) or len(new200) != 200:
        raise ValueError('Unexpected parent cohort')
    # Reader code must be the code that produced the archived answers.
    same_reader = {name: sha(ROOT / name) == sha(parent / 'runtime' / name) for name in READER_FILES}
    if not all(same_reader.values()):
        raise ValueError('Reader code differs from the frozen parent runtime: ' + str(same_reader))
    out.mkdir(parents=True)
    reference, meta, maxima, labels_total, reproduced = {}, {}, {}, {}, 0
    for uid in ids:
        case, run = parent / 'cases' / uid, parent / 'runs' / uid
        result = read(run / 'result.json')
        if not result['complete'] or result['error']:
            raise ValueError('Parent case is not a clean success: ' + uid)
        question, original = read(case / 'question.json'), read(case / 'original_qa.json')
        sources, selection = read(run / 'sources.json'), read(run / 'selection.json')
        labels = core.final_labels(run)
        arms = core.build_arms(sources, selection, labels, read(case / 'archive.json'), result['final_certificate'])
        if arms['kept_all'] != read(run / 'retained.json'):
            raise ValueError('Kept rows differ from the archived retained set: ' + uid)
        meta[uid] = {}
        for name, rows in arms.items():
            final = core.reader_input(original, rows)
            if len(final['prompts']) != 1:
                raise ValueError('Reader needs one untruncated prompt')
            tokens = len(tokenizer.apply_chat_template([dict(role='system', content=final['head']),
                dict(role='user', content=final['prompts'][0])], tokenize=True, add_generation_prompt=True))
            if tokens > limit or tokens + reserve > native:
                raise ValueError(f'Reader capacity exceeded: {uid} {name} {tokens}')
            if tokens > maxima.get(name, dict(tokens=0))['tokens']:
                maxima[name] = dict(tokens=tokens, question_id=uid)
            meta[uid][name] = dict(rows=len(rows), input_tokens=tokens)
            write(out / 'cases' / uid / 'arms' / (name + '.json'), dict(arm=name, rows=rows, final_input=final))
        archived = read(run / 'Qplus' / 'final_input.json')
        reproduced += read(out / 'cases' / uid / 'arms' / 'kept_all.json')['final_input'] == archived
        if meta[uid]['kept_all']['input_tokens'] != result['arms']['Qplus']['input_tokens']:
            raise ValueError('Token count differs from the archived reader call: ' + uid)
        for label in labels.values():
            labels_total[label] = labels_total.get(label, 0) + 1
        reference[uid] = str(result['arms']['Qplus']['answer']['selected_option'])
        write(out / 'cases' / uid / 'question.json', question)
        write(out / 'cases' / uid / 'labels.json', labels)
        # Navigation/selection provenance stays in the parent; bind it by hash.
        write(out / 'cases' / uid / 'binding.json', dict(parent_run=str(run), parent_case=str(case),
            stop_reason=result['stop_reason'], retrievals=result['retrievals'],
            parent_files={str(p): sha(p) for p in [run / 'result.json', run / 'sources.json', run / 'selection.json',
                run / 'retained.json', run / 'Qplus' / 'final_input.json', case / 'archive.json',
                case / 'question.json', case / 'original_qa.json']}))
    if reproduced != len(ids):
        raise ValueError('kept_all does not reproduce every archived reader input')
    cfg['models'].update(cuda_allocator_limit_mib=POOL_MIB, cuda_physical_pool_mib=POOL_MIB)
    write(out / 'qa_config.json', cfg)
    write(out / 'cohort.json', ids)
    write(out / 'cohorts.json', {'original300': [u for u in ids if u not in set(new200)],
                                 'additional200': [u for u in ids if u in set(new200)], 'all500': ids})
    write(out / 'evaluation_only.json', read(parent / 'evaluation_only.json'))
    write(out / 'reference_archived_qplus.json', reference)
    write(out / 'rows_meta.json', meta)
    n = len(ids)
    write(out / 'experiment.json', dict(version=core.VERSION, created_at=now(), planned=n, arms=ARMS,
        baseline=core.BASELINE, parent=str(parent), parent_report_sha256=sha(parent / 'report.json'),
        reader=dict(operation=core.READER_OPERATION, presentation='compact SCRIPT view',
            protocol='strict constrained "prediction: <letter>"', model=cfg['models']['vlm'],
            decoding='greedy', call_cap_seconds=CALL_CAP_SECONDS),
        model_calls='final reader only; no filter, audit, navigation or extraction call is repeated',
        selection_inputs='archived Q4 final labels, sources, scene archive and final-audit citations; no gold label',
        resource=dict(admission_mib=ADMISSION_MIB, physical_pool_mib=POOL_MIB, maximum_model_workers=1,
            gpu='chosen explicitly at launch; none is pre-authorized by preparation'),
        cost_scope=dict(reported='reader input/output tokens and synchronized reader seconds per arm',
            excluded='all archived Q4 processing and the N source dependency that produced labels, sources and citations; '
                     'model load and functional gate are reported separately',
            caveat='shared GPU observations, not controlled speed ratios'),
        evaluation_scope='Public labeled 500 already used repeatedly; post-analysis diagnostic, not an unseen holdout.',
        interpretation_limits=['uniform arms sample merged source rows, so matched row counts are approximate caption counts',
            'direct_witness uses citations from an audit that saw the options (never the gold label)',
            'kept_all keeps the archived non-chronological append order; every other arm is chronological',
            'full180_time is not a selection-free pipeline cost estimate; it only fixes the reader input'],
        failure_policy='No automatic retry. Any invalid generation or runtime error stops the run and is kept.',
        automatic_retry=False, q6_resumed=False))
    files = [p for folder in ('script', 'script_core') for p in (ROOT / folder).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py', '.cpp')]
    files += [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]
    for source in files:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    write(out / 'validation' / 'prepare_audit.json', dict(at=now(), passed=True, questions=n,
        archived_reader_inputs_reproduced=reproduced, reader_code_same_as_parent_runtime=same_reader,
        final_label_counts=labels_total, capacity=dict(maxima=maxima, configured=limit, native=native, output_reserve=reserve),
        per_arm={a: dict(mean_rows=sum(meta[u][a]['rows'] for u in ids) / n,
                         mean_input_tokens=sum(meta[u][a]['input_tokens'] for u in ids) / n,
                         empty_inputs=sum(meta[u][a]['rows'] == 0 for u in ids)) for a in ARMS},
        checks='nested arm sets, chronological order, literal text, final labels reproduce archived decisions, '
               'scene closure covers all captions, archived token counts; no model call'))
    manifest = {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()}
    write(out / 'frozen_hashes.json', manifest)
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=n,
                                          note='Not launched. Launch needs an explicit GPU choice.'))
    return dict(out=str(out), frozen_files=len(manifest), questions=n, reader_calls=n * len(ARMS))


def verify(out):
    for rel, expected in read(out / 'frozen_hashes.json').items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen replay file changed: ' + rel)
    for uid in read(out / 'cohort.json')[:25]:   # parent spot check; full parent hashes stay in binding.json
        for name, expected in read(out / 'cases' / uid / 'binding.json')['parent_files'].items():
            if sha(name) != expected:
                raise ValueError('Parent Q4 file changed: ' + name)


def collect(out, arms=ARMS):
    results = {}
    for uid in read(out / 'cohort.json'):
        folder = out / 'runs' / uid
        if (folder / 'result.json').exists():
            results[uid] = {arm: read(folder / (arm + '.json')) for arm in arms}
    return results


def report(out):
    cohorts, results = read(out / 'cohorts.json'), collect(out)
    gold, reference, meta = read(out / 'evaluation_only.json'), read(out / 'reference_archived_qplus.json'), read(out / 'rows_meta.json')
    value = dict(updated_at=now(), version=core.VERSION, baseline=core.BASELINE,
        groups={name: core.summarize(results, ids, gold, reference, meta) for name, ids in cohorts.items()},
        setup=read(out / 'setup.json') if (out / 'setup.json').exists() else None,
        functional_gate=read(out / 'validation/functional_gate.json') if (out / 'validation/functional_gate.json').exists() else None,
        failure=read(out / 'failure.json') if (out / 'failure.json').exists() else None,
        experiment={k: read(out / 'experiment.json')[k] for k in ('cost_scope', 'evaluation_scope', 'interpretation_limits')})
    value['complete'] = value['groups']['all500']['complete']
    write(out / 'report.json', value)
    return dict(complete=value['complete'], completed=value['groups']['all500']['completed'],
                arms={a: v['correct'] for a, v in value['groups']['all500']['arms'].items()})


def answer(backend, final, options, synchronize):
    """One strict reader call through the same backend operation Q4 used."""
    backend.deadline = time.monotonic() + CALL_CAP_SECONDS
    backend.model_tokens = {}
    synchronize()
    began = time.monotonic()
    value = backend.call(core.READER_OPERATION, dict(inputs=final, options=options))
    synchronize()
    seconds = time.monotonic() - began
    option = str(value.get('data', {}).get('selected_option'))
    if option not in {str(i) for i in range(len(options))}:
        raise ValueError('Invalid strict reader answer')
    return dict(selected_option=option, raw=value['raw'], decoder=value['decoder'], seconds=seconds,
                input_tokens=value['usage']['input_tokens'], output_tokens=value['usage']['output_tokens'])


def functional_gate(out, backend, synchronize):
    """Synthetic real-model check of the call path. Accuracy on benchmark data is not used."""
    from script.controlled_memory_io import START, END
    # Only the generic instruction head is borrowed; question, options and
    # observations are synthetic and pass through the real input builder.
    head = read(out / 'cases' / read(out / 'cohort.json')[0] / 'arms' / 'question_only.json')['final_input']['head']
    rows = [dict(source_id=f'S{i}', text='The person opens a door.', intervals=[[i, i + 1]],
                 source_text='#C The person opens a door.', body_offset=3) for i in range(6)]
    options = ['A door.', 'A book.', 'A bag.', 'A box.', 'A bottle.']
    letters = ''.join(f' {chr(65 + i)}: {o} \n' for i, o in enumerate(options))
    original = dict(query_id='functional', head=head, prompts=[
        'Here are a few examples. \nNone \n\n###\n\n' + START + 'placeholder' + END +
        ' What does the person open? \n Options: \n' + letters + '\n###\n\n The prediction, explanation, confidence is '
        "(please response in the format of 'prediction: \n explanation: \n confidence: \n '):"])
    began = time.monotonic()
    first, second, empty = (answer(backend, core.reader_input(original, x), options, synchronize)
                            for x in (rows, rows, []))
    checks = dict(legal_strict_outputs=all(x['raw'] == 'prediction: ' + chr(65 + int(x['selected_option']))
                                           for x in (first, second, empty)),
                  repeated_input_same_answer=first['selected_option'] == second['selected_option'],
                  repeated_input_same_tokens=first['input_tokens'] == second['input_tokens'],
                  obvious_evidence_read=first['selected_option'] == '0',
                  single_output_protocol=all(x['output_tokens'] <= 8 for x in (first, second, empty)))
    gate = dict(at=now(), passed=all(checks.values()), checks=checks, calls=[first, second, empty],
                gate_wall_seconds=time.monotonic() - began, benchmark_accuracy_used=False)
    write(out / 'validation' / 'functional_gate.json', gate)
    if not gate['passed']:
        raise RuntimeError('Reader replay functional gate failed')
    return gate


def work(out, arms=ARMS):
    verify(out)
    if (out / 'runs').exists():
        raise RuntimeError('Fresh worker refuses to repeat or skip already attempted questions')
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'qa_config.json')
    began = time.monotonic()
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024**2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    details = backend.call('prepare_vlm', {})
    torch.cuda.synchronize()
    write(out / 'setup.json', dict(at=now(), model_load_and_pool_seconds=time.monotonic() - began, details=details,
        physical_pool=status(), model=cfg['models']['vlm'], pid=os.getpid(),
        torch_version=torch.__version__, cuda_version=torch.version.cuda))
    functional_gate(out, backend, torch.cuda.synchronize)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        options = read(out / 'cases' / uid / 'question.json')['options']
        folder = out / 'runs' / uid
        for arm in arms:
            write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, arm=arm,
                question_number=index + 1, completed=index, planned=len(ids), stage_started_unix=time.time(),
                hard_allowance_seconds=CALL_CAP_SECONDS + 30, pid=os.getpid()))
            final = read(out / 'cases' / uid / 'arms' / (arm + '.json'))['final_input']
            write(folder / (arm + '.json'), answer(backend, final, options, torch.cuda.synchronize))
        write(folder / 'result.json', dict(question_id=uid, complete=True, at=now(),
              peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        print(json.dumps(dict(at=now(), completed=index + 1, id=uid)), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


@contextmanager
def owned_process(command, **kwargs):
    """Keep the GPU lease until this controller's complete process group exits."""
    child = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        yield child
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def supervise(out, gpu, entry='script/run_q4_reader_replay.py', summarize=None, admission_mib=ADMISSION_MIB):
    """`entry`/`summarize` let a sibling replay reuse this controller with its own arms;
    `admission_mib` lets it match a larger physical pool."""
    from script.gpu_queue import acquire
    summarize = summarize or report
    verify(out)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'launch.json').exists():
            raise ValueError('Replay already launched; do not restart this controller')
        gpus = [str(g) for g in gpu] if isinstance(gpu, (list, tuple)) else [str(gpu)]
        policy = dict(preference=gpus, minimum_free_mib=admission_mib, stable_observations=3)
        write(out / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, resource_policy=policy))
        planned = len(read(out / 'cohort.json'))
        def update(state, **values):
            write(out / 'queue_status.json', dict(at=now(), state=state, controller_pid=os.getpid(),
                allowed_gpu_indices=gpus, maximum_model_workers=1, planned=planned, **values))
        try:
            update('waiting_for_gpu')
            with acquire(policy, lambda x: update('waiting_for_gpu', **x)) as (lease, _):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease['uuid'], VIDEOAGENT_GPU_LEASE=lease['reservation_id'],
                    VIDEOAGENT_PHYSICAL_CUDA_POOL='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                    TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                    PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
                with (out / 'worker.log').open('x') as log:
                    with owned_process([sys.executable, '-u', str(ROOT / entry),
                            'work', '--out', str(out)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
                        update('loading_and_gating', gpu=lease, worker_pid=child.pid)
                        started = time.time()
                        while child.poll() is None:
                            progress = read(out / 'progress.json') if (out / 'progress.json').exists() else None
                            if progress and progress['state'] != 'complete':
                                if time.time() - progress['stage_started_unix'] > progress['hard_allowance_seconds']:
                                    raise TimeoutError('Hard watchdog: reader call exceeded its deadline')
                                update('running', gpu=lease, worker_pid=child.pid, progress=progress)
                            elif not progress and time.time() - started > 900:
                                raise TimeoutError('Hard watchdog: loading/functional gate exceeded 900 seconds')
                            time.sleep(5)
                        if child.returncode:
                            raise RuntimeError(f'Replay worker exited {child.returncode}; see worker.log')
                        if not summarize(out)['complete']:
                            raise RuntimeError('Worker exited without completing every question')
                        update('complete', completed=planned, gpu=lease, worker_pid=child.pid)
        except BaseException as exc:
            write(out / 'failure.json', dict(at=now(), type=type(exc).__name__, message=str(exc)))
            update('failed', error=dict(type=type(exc).__name__, message=str(exc)))
            if (out / 'cohorts.json').exists():
                summarize(out)
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parent', type=Path, default=ROOT / 'workdirs/Q4-adaptive-500-20261105-r1')
    p.add_argument('--gpu', choices=['0', '1', '2', '3'], help='required for supervise; no default GPU')
    a = p.parse_args()
    out = a.out.resolve()
    if a.command == 'prepare':
        value = prepare(out, a.parent.resolve())
    elif a.command == 'verify':
        verify(out)
        value = dict(verified=True)
    elif a.command == 'report':
        value = report(out)
    elif a.command == 'supervise':
        if a.gpu is None:
            p.error('supervise needs an explicit --gpu')
        value = supervise(out, a.gpu)
    else:
        value = work(out)
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
