"""Freeze and run a separately metered VideoTree reproduction on the original500."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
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
from script_core.videotree_measurement import write, summarize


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


def prepare(out, q4, gpu):
    if out.exists():
        raise ValueError('Use a new measurement directory')
    archive = ROOT / 'docs/experiments/Early_Schemes_Records_2026-11-01.json'
    old = read(archive)['records']['full-temporal-videotree-500-20261027-r1']['metadata']
    cohorts = old['cohorts.json']
    ids = cohorts['500']
    if len(ids) != 500 or len(set(ids)) != 500 or ids != read(q4 / 'cohort.json'):
        raise ValueError('Original VideoTree and current Q4 cohorts differ')
    labels = old['evaluation_only.json']
    if labels != read(q4 / 'evaluation_only.json'):
        raise ValueError('Archived evaluation labels differ')
    data = ROOT / 'data/EgoSchema/egoschema'
    annotations, captions = read(data / 'subset_anno.json'), read(data / 'lavila_subset.json')
    packets, features = {}, {}
    for uid in ids:
        annotation = annotations[uid]
        question = dict(question_id=uid, video_id=uid, question=annotation['question'],
                        options=[annotation[f'option {i}'] for i in range(5)])
        if annotation['truth'] != labels[uid] or read(q4 / 'cases' / uid / 'question.json') != question:
            raise ValueError('Original questions/options/labels differ: ' + uid)
        feature = (ROOT / 'data/EgoSchema/egoschema_features' / (uid + '.pt')).resolve()
        features[str(feature)] = sha(feature)
        packets[uid] = dict(question=question, feature_uri=str(feature), feature_sha256=features[str(feature)],
                           captions=[dict(id=f'C{i}', interval=[i, i+1], text=t)
                                     for i, t in enumerate(captions[uid])])
    out.mkdir(parents=True)
    for uid, packet in packets.items():
        write(out / 'inputs' / (uid + '.json'), packet)
    cfg = deepcopy(old['config.json'])
    cfg['models'].update(cuda_allocator_limit_mib=38912, cuda_physical_pool_mib=38912)
    cfg['compatibility']['cache_directory'] = ''
    write(out / 'config.json', cfg)
    write(out / 'cohorts.json', cohorts)
    write(out / 'evaluation_only.json', labels)
    write(out / 'historical_report.json', old['report.json'])
    write(out / 'experiment.json', dict(created_at=now(), planned=500,
        method='Original local VideoTree; observational token/time instrumentation',
        q4_reference=str(q4), archive_reference=str(archive), archive_sha256=sha(archive),
        allowed_gpu_indices=[str(gpu)], maximum_model_workers=1,
        resource_policy=dict(preference=[str(gpu)], minimum_free_mib=40960, stable_observations=3),
        physical_pool_mib=38912, model_residency='one model across gates and all questions',
        protocol=dict(seed=0, temperature=0, max_new_tokens=1024, width_clusters=[8,16,32],
                      relevance_threshold=4, original_relevance_retries=3, depth=[4,4],
                      qa='qa_standard with original parser and explicit-declaration recovery',
                      width_call_cap_seconds=600, qa_call_cap_seconds=150),
        cost_scope=dict(tokens='actual model input/output tensor lengths; includes every relevance retry',
            final_qa='successful questions only; forward includes tokenization/generation/decode/parse',
            processing='width + CPU depth + final QA; model setup and gates separate',
            case_wall='includes raw-file persistence and local JSON/tempfile work',
            offline='reuse original 1FPS LaViLa captions/EVA features; generation cost not measured',
            caveats='shared GPU, new date and physical allocator; not controlled speed ratios'),
        historical_results_replaced=False, q6_resumed=False, automatic_retry=False))
    files = [p for folder in ('script', 'script_core', 'kmeans_pytorch')
             for p in (ROOT / folder).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py', '.cpp')]
    files += [ROOT / name for name in ('model.py', 'prompts.py', 'util.py', 'dataset.py',
                                      'adaptive_breath_expansion.py', 'depth_expansion.py', 'eval.py')]
    for source in files:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    for folder in ('data', 'checkpoints'):
        (out / 'runtime' / folder).symlink_to((ROOT / folder).resolve(), target_is_directory=True)
    manifest = {str(p.relative_to(out)):sha(p) for p in out.rglob('*')
                if p.is_file() and not p.is_symlink() and 'data' not in p.relative_to(out).parts
                and 'checkpoints' not in p.relative_to(out).parts}
    write(out / 'frozen_hashes.json', manifest)
    write(out / 'dataset_hashes.json', dict(features=features,
        metadata={str(data / n):sha(data / n) for n in ('subset_anno.json','lavila_subset.json')}))
    write(out / 'dataset_hashes.sha256.json', {'sha256':sha(out / 'dataset_hashes.json')})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=500))
    report(out)
    return dict(out=str(out), frozen_files=len(manifest), questions=len(ids))


def verify(out):
    for rel, expected in read(out / 'frozen_hashes.json').items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen measurement file changed: ' + rel)
    if sha(out / 'dataset_hashes.json') != read(out / 'dataset_hashes.sha256.json')['sha256']:
        raise ValueError('Dataset manifest changed')
    for category in read(out / 'dataset_hashes.json').values():
        for name, expected in category.items():
            if sha(name) != expected:
                raise ValueError('Dataset changed: ' + name)


def report(out):
    cohorts, labels = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
    rows = {u:read(out / 'runs' / u / 'result.json') for u in cohorts['500']
            if (out / 'runs' / u / 'result.json').exists()}
    groups = {k:summarize(rows, v, labels) for k,v in cohorts.items() if k in ('300','additional200','500')}
    value = dict(updated_at=now(), complete=groups['500']['complete'], groups=groups,
                 cost_scope=read(out / 'experiment.json')['cost_scope'],
                 setup=read(out / 'setup.json') if (out / 'setup.json').exists() else None,
                 historical_results_replaced=False)
    write(out / 'report.json', value)
    return value


def functional_gate(out, observed):
    """Real synthetic width/depth/QA plus original-forward identity on same model."""
    import torch
    from script_core.videotree_measurement import run_case
    folder = out / 'validation' / 'functional'
    folder.mkdir(parents=True, exist_ok=True)
    feature = folder / 'features.pt'
    torch.save(torch.eye(32), feature)
    packet = dict(question=dict(question_id='measurement-functional',
        question='What does the person open?',
        options=['A door.', 'A book.', 'A bag.', 'A box.', 'A bottle.']),
        captions=[dict(id=f'C{i}', interval=[i,i+1], text='The person opens a door.') for i in range(32)],
        feature_uri=str(feature))
    began = time.monotonic()
    value = run_case(packet, observed, folder)
    if value['error']:
        raise RuntimeError('VideoTree functional gate failed: ' + str(value['error']))
    qa_event = [e for e in observed.events if e['stage'] == 'qa'][-1]
    inputs = read(folder / 'qa_inputs.json')
    observed.qa.model.generate = observed.original_generate
    observed.qa.stopping_criteria = None
    try:
        torch.cuda.synchronize()
        reference_started = time.monotonic()
        pred, info = observed.qa.forward(inputs['head'], inputs['prompts'])
        torch.cuda.synchronize()
        reference_seconds = time.monotonic() - reference_started
    finally:
        observed.qa.model.generate = observed.generate
    checks = dict(original_prediction_equal=str(pred) == value['answer'],
        raw_text_equal=info['response'] == value['response'],
        input_tokens_equal=info['prompt_tokens'] == value['stages']['qa']['input_tokens'],
        output_tokens_equal=info['completion_tokens'] == value['stages']['qa']['output_tokens'],
        original_prompt_equal=qa_event['head'] == inputs['head'] and qa_event['prompts'] == inputs['prompts'],
        all_generation_tokens_recorded=all(g['output_tokens'] is not None
            for e in observed.events for g in e['generations']),
        no_label_used='truth' not in packet['question'], selected_valid=bool(value['selected_seconds']))
    gate = dict(at=now(), passed=all(checks.values()), checks=checks,
        processing_seconds=value['processing_seconds'], reference_seconds=reference_seconds,
        gate_wall_seconds=time.monotonic()-began, accuracy_used_for_gate=False,
        token_totals=value['usage'])
    write(out / 'validation' / 'functional_gate.json', gate)
    if not gate['passed']:
        raise RuntimeError('Measurement changed original forward or lost token accounting')
    observed.events.clear()
    return gate


def work(out):
    verify(out)
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'config.json')
    began = time.monotonic()
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    from script_core.videotree_tools import OriginalModel
    from script_core.videotree_measurement import ObservedModel, run_case
    torch.set_num_threads(4)
    backend = LocalModels(cfg)
    original = OriginalModel(backend)
    observed = ObservedModel(original.qa, torch.cuda.synchronize)
    torch.cuda.synchronize()
    write(out / 'setup.json', dict(at=now(), model_load_and_pool_seconds=time.monotonic()-began,
        physical_pool=status(), model=cfg['models']['vlm'], pid=os.getpid(),
        torch_version=torch.__version__, cuda_version=torch.version.cuda))
    functional_gate(out, observed)
    ids = read(out / 'cohorts.json')['500']
    for index, uid in enumerate(ids):
        if (out / 'runs' / uid / 'result.json').exists():
            raise RuntimeError('Fresh worker refuses to repeat/skip already attempted questions')
        packet = read(out / 'inputs' / (uid + '.json'))
        if sha(packet['feature_uri']) != packet['feature_sha256']:
            raise RuntimeError('Feature changed during run: ' + uid)
        def on_stage(stage, allowance):
            write(out / 'progress.json', dict(at=now(), state='running', question_id=uid,
                question_number=index+1, completed=index, planned=len(ids), stage=stage,
                stage_started_unix=time.time(), hard_allowance_seconds=allowance+30, pid=os.getpid()))
        result = run_case(packet, observed, out / 'runs' / uid, on_stage)
        print(json.dumps(dict(at=now(), completed=index+1, id=uid, error=result['error'],
                              processing_seconds=result['processing_seconds'], usage=result['usage'])), flush=True)
        report(out)
        observed.events.clear()
        if result['fatal']:
            raise RuntimeError('VideoTree infrastructure failure; no automatic retry: ' + str(result['error']))
    write(out / 'progress.json', dict(at=now(), state='complete', completed=500, planned=500, pid=os.getpid()))


def supervise(out):
    from script.gpu_queue import acquire
    verify(out)
    with (out / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / 'launch.json').exists():
            raise ValueError('Measurement already launched; do not restart this controller')
        spec = read(out / 'experiment.json')
        write(out / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv))
        def update(state, **values):
            write(out / 'queue_status.json', dict(at=now(), state=state, controller_pid=os.getpid(),
                allowed_gpu_indices=spec['allowed_gpu_indices'], maximum_model_workers=1, **values))
        child = None
        try:
            update('waiting_for_gpu')
            with acquire(spec['resource_policy'], lambda x:update('waiting_for_gpu', **x)) as (gpu, _):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid'], VIDEOAGENT_GPU_LEASE=gpu['reservation_id'],
                    VIDEOAGENT_PHYSICAL_CUDA_POOL='1', TOKENIZERS_PARALLELISM='false',
                    HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                    PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
                with (out / 'worker.log').open('x') as log:
                    with owned_process([sys.executable, str(ROOT/'script/measure_videotree.py'),
                        'work', '--out', str(out)], cwd=ROOT, env=env,
                        stdout=log, stderr=subprocess.STDOUT) as child:
                        update('loading_and_gating', gpu=gpu, worker_pid=child.pid)
                        child_started = time.time()
                        while child.poll() is None:
                            progress = read(out/'progress.json') if (out/'progress.json').exists() else None
                            if progress and progress['state'] != 'complete':
                                if time.time() - progress['stage_started_unix'] > progress['hard_allowance_seconds']:
                                    raise TimeoutError('Hard watchdog: VideoTree stage exceeded deadline')
                                update('running', gpu=gpu, worker_pid=child.pid, progress=progress)
                            elif not progress and time.time()-child_started > 900:
                                raise TimeoutError('Hard watchdog: loading/functional gate exceeded 900 seconds')
                            time.sleep(5)
                        if child.returncode:
                            raise RuntimeError(f'Measurement worker exited {child.returncode}; see worker.log')
                        current = report(out)
                        if not current['complete']:
                            raise RuntimeError('Worker exited without completing500')
                        update('complete', completed=500, planned=500, gpu=gpu, worker_pid=child.pid)
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            write(out / 'failure.json', dict(at=now(), type=type(exc).__name__, message=str(exc)))
            update('failed', error=dict(type=type(exc).__name__, message=str(exc)))
            raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare','verify','report','supervise','work'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--q4', type=Path, default=ROOT/'workdirs/Q4-adaptive-500-20261105-r1')
    p.add_argument('--gpu', choices=['0','1','2','3'], default='2')
    a = p.parse_args()
    out = a.out.resolve()
    if a.command == 'prepare':
        value = prepare(out, a.q4.resolve(), a.gpu)
    elif a.command == 'verify':
        verify(out)
        value = dict(verified=True)
    elif a.command == 'report':
        value = report(out)
    elif a.command == 'supervise':
        value = supervise(out)
    else:
        value = work(out)
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
