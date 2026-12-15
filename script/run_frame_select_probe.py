"""Follow-up to plan A: does SCRIPT's evidence choose better frames than uniform sampling?

Per question, letter scores (same scorer as frame-probe-A) for:
  guided_text_frames / guided_frames_only    16 frames at SCRIPT 'direct' evidence times
                                             (farthest-point fill; uniform when no direct rows)
  u32_text_frames / u32_frames_only          32 uniform frames (how far more frames go)
The uniform-16 scores are frozen copies from frame-probe-A-500-20261113-r1.

Primary comparison (fixed before running): guided_text_frames vs uniform16 text_frames on Rest-200,
success = >= 4 more correct with exact McNemar p < .05. Gold labels are read only in report.
"""
import argparse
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
from script import run_frame_probe as probe
from script_core import frame_probe as fp
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_select_probe.py'
CONDITIONS = ('guided_text_frames', 'guided_frames_only', 'u32_text_frames', 'u32_frames_only')


def frame_list(uid, times):
    return [dict(time=t, path=str(probe.FRAMES / uid / f'{t}.jpg'), sha256=sha(probe.FRAMES / uid / f'{t}.jpg')) for t in times]


def prepare(out, parent, replay):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(parent / 'report.json').get('complete'):
        raise ValueError('Uniform-16 probe is not complete')
    base.verify(parent)
    ids = read(parent / 'cohort.json')
    out.mkdir(parents=True)
    with_direct = 0
    for uid in ids:
        source, case = parent / 'cases' / uid, out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        shutil.copyfile(source / 'question.json', case / 'question.json')
        for arm in calib.SOURCE_ARMS:
            shutil.copyfile(source / 'arms' / (arm + '.json'), case / 'arms' / (arm + '.json'))
        direct_file = replay / 'cases' / uid / 'arms' / 'direct_only.json'
        direct = read(direct_file)['rows']
        seconds = [int(a) for row in direct for a, b in row['intervals']]
        with_direct += bool(direct)
        write(case / 'frames.json', frame_list(uid, fp.guided_times(seconds)))        # guided 16
        write(case / 'frames32.json', frame_list(uid, fp.frame_times(32)))
        write(case / 'direct_seconds.json', sorted(set(seconds)))
        shutil.copyfile(parent / 'runs' / uid / 'scores.json', case / 'uniform16_scores.json')
        write(case / 'binding.json', dict(parent=str(parent), parent_files={
            str(p): sha(p) for p in [source / 'question.json', direct_file, parent / 'runs' / uid / 'scores.json']}))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(parent / name, out / name)
    write(out / 'experiment.json', dict(
        version=fp.SELECT_VERSION, created_at=now(), planned=len(ids), parent=str(parent), replay=str(replay),
        questions_with_direct_rows=with_direct,
        guided='16 frames at the start seconds of rows SCRIPT labeled direct (final labels of the archived run); '
               '>16 seconds -> 16 evenly by rank; fewer -> farthest-point fill over 0..179; none -> the uniform 16',
        uniform32=fp.frame_times(32), conditions=list(CONDITIONS),
        primary='guided_text_frames vs uniform16 text_frames on Rest-200',
        success_criterion='Rest-200: >= 4 more correct with exact McNemar p < .05',
        evaluation_scope='Public labeled questions; diagnostic, not an unseen holdout.',
        failure_policy='No automatic retry. Errors stop the run and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for source in files + [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids)))
    return dict(out=str(out), questions=len(ids), with_direct=with_direct)


def work(out):
    base.verify(out)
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
          physical_pool=status(), model=cfg['models']['vlm'], pid=os.getpid(), torch_version=torch.__version__))
    base.functional_gate(out, backend, torch.cuda.synchronize)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(out, scorer)
    _, processor = backend.load('vlm')
    frames_scorer = probe.FrameScorer(scorer, processor)
    probe.frame_gate(out, scorer, frames_scorer)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, question_number=index + 1,
              completed=index, planned=len(ids), stage_started_unix=time.time(),
              hard_allowance_seconds=probe.QUESTION_ALLOWANCE, pid=os.getpid()))
        case = out / 'cases' / uid
        finals = {a: read(case / 'arms' / (a + '.json'))['final_input'] for a in calib.SOURCE_ARMS}
        guided, u32 = read(case / 'frames.json'), read(case / 'frames32.json')
        gi, ui = frames_scorer.images(guided), frames_scorer.images(u32)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        value = dict(question_id=uid,
                     guided_text_frames=frames_scorer.letters(finals['kept_time'], guided, gi),
                     guided_frames_only=frames_scorer.letters(finals['question_only'], guided, gi),
                     u32_text_frames=frames_scorer.letters(finals['kept_time'], u32, ui),
                     u32_frames_only=frames_scorer.letters(finals['question_only'], u32, ui))
        torch.cuda.synchronize()
        value.update(seconds=time.monotonic() - t0, complete=True, at=now(), peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write(out / 'runs' / uid / 'scores.json', value)
        print(json.dumps(dict(at=now(), completed=index + 1, id=uid)), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(out):
    ids, cohorts = read(out / 'cohort.json'), read(out / 'cohorts.json')
    pred, tokens, seconds = {}, {}, []
    for uid in ids:
        path = out / 'runs' / uid / 'scores.json'
        if not path.exists():
            continue
        s, u16 = read(path), read(out / 'cases' / uid / 'uniform16_scores.json')
        rows = {k: s[k]['normalized'] for k in CONDITIONS}
        rows.update(text=u16['text']['normalized'], u16_text_frames=u16['text_frames']['normalized'],
                    u16_frames_only=u16['frames_only']['normalized'])
        pred[uid] = {k: calib.rc.argmax(v) for k, v in rows.items()}
        seconds.append(s['seconds'])
        for k in CONDITIONS:
            tokens.setdefault(k, []).append(s[k]['tokens'])
    complete = len(pred) == len(ids)
    value = dict(updated_at=now(), planned=len(ids), completed=len(pred), complete=complete)
    if complete:
        gold = read(out / 'evaluation_only.json')
        col = lambda k: {u: p[k] for u, p in pred.items()}
        groups = dict(dev=cohorts['dev'], rest=cohorts['rest'], all500=cohorts['dev'] + cohorts['rest'])
        direct = [u for u in ids if read(out / 'cases' / u / 'direct_seconds.json')]
        groups['with_direct_rows'] = direct
        pairs = [('guided_text_frames', 'u16_text_frames'), ('guided_frames_only', 'u16_frames_only'),
                 ('u32_text_frames', 'u16_text_frames'), ('u32_frames_only', 'u16_frames_only'),
                 ('guided_text_frames', 'text'), ('guided_text_frames', 'guided_frames_only'),
                 ('u32_text_frames', 'u32_frames_only')]
        value['correct'] = {k: {g: sum(col(k)[u] == int(gold[u]) for u in ids_) for g, ids_ in groups.items()}
                            for k in pred[ids[0]]}
        value['paired'] = {f'{a}__vs__{b}': {g: fp.compare(col(a), col(b), ids_, gold) for g, ids_ in groups.items()}
                           for a, b in pairs}
        value['mean_input_tokens'] = {k: sum(v) / len(v) for k, v in tokens.items()}
        value['mean_seconds_per_question'] = sum(seconds) / len(seconds)
        value['criterion'] = read(out / 'experiment.json')['success_criterion']
    write(out / 'report.json', value)
    return dict(complete=complete, completed=len(pred))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--parent', type=Path, default=ROOT / 'workdirs/frame-probe-A-500-20261113-r1')
    a.add_argument('--replay', type=Path, default=ROOT / 'workdirs/Q4-reader-replay-500-20261112-r1')
    a.add_argument('--gpu', choices=['0', '1', '2', '3'])
    x = a.parse_args()
    out = x.out.resolve()
    if x.command == 'prepare':
        value = prepare(out, x.parent.resolve(), x.replay.resolve())
    elif x.command == 'verify':
        base.verify(out)
        value = dict(verified=True)
    elif x.command == 'report':
        value = report(out)
    elif x.command == 'supervise':
        if x.gpu is None:
            a.error('supervise needs an explicit --gpu')
        value = base.supervise(out, x.gpu, entry=ENTRY, summarize=report)
    else:
        value = work(out)
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
