"""Reader-side probe: frame resolution, shifted uniform phases, option-order rotation (script_core/reader_tta.py).

  prepare   CPU. Inputs from frame-sim (same question_only / full180_time finals and uniform 16 frames as
            frame-clean); frame lists per pass; rotated-option finals (checked: rotation 0 reproduces the
            archived prompt exactly, every rotation keeps the option block intact); freeze.
  supervise --shard i --shards n --gpu 0123   (shared-GPU admission, no automatic retry)
  report    CPU. Gold labels are read only here.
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
from script import run_frame_clean as clean
from script import run_frame_sim as rfs
from script_core import reader_tta as rt
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_reader_tta.py'
FRAME_SIM = clean.WORK / 'frame-sim-500-20261126-r1'
FRAME_CLEAN = rfs.FRAME_CLEAN
TEXT_FILES = rfs.TEXT_FILES


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(FRAME_SIM / 'cohort.json')
    out.mkdir(parents=True)
    sets = rt.frame_sets()
    for uid in ids:
        src, case = FRAME_SIM / 'cases' / uid, out / 'cases' / uid
        shutil.copytree(src, case, ignore=shutil.ignore_patterns('frames_*.json', 'selection.json'))
        if [f['time'] for f in read(case / 'frames.json')] != sets['u16']:
            raise ValueError('Anchor frames differ for ' + uid)
        for key, times in sets.items():
            write(case / f'frames_{key}.json', rfs.frame_list(uid, times))
        (case / 'arms_rot').mkdir()
        for t, f in TEXT_FILES.items():
            final = read(case / 'arms' / (f + '.json'))['final_input']
            if len(final['prompts']) != 1:
                raise ValueError('Expected one prompt')
            if rt.rotate_prompt(final['prompts'][0], 0) != final['prompts'][0]:
                raise ValueError('Rotation 0 does not reproduce the prompt for ' + uid)
            for k in rt.ROTATIONS:
                rotated = dict(final, prompts=[rt.rotate_prompt(final['prompts'][0], k)])
                write(case / 'arms_rot' / f'{t}_r{k}.json', dict(final_input=rotated, rotation=k))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(FRAME_SIM / name, out / name)
    write(out / 'experiment.json', dict(
        version=rt.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), scored_arms=list(rt.SCORED_ARMS),
        arms=list(rt.ARMS), sources=dict(frame_sim=str(FRAME_SIM), frames=str(probe.FRAMES)),
        frame_sets=sets, heights=rt.HEIGHTS,
        ensembles={k: list(v) for k, v in rt.ENSEMBLES.items()},
        ensemble_rule='mean of renormalized letter probabilities (original option order)',
        rotation_rule='letter i shows original option (i + k) mod 5; scores mapped back before use',
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in rt.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05; 10 primary comparisons, uncorrected',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'frame note text unchanged ("sampled uniformly"; true for every pass here)',
                  'height 364 slightly upsamples the 360-high source frames'],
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
    return dict(questions=len(ids), frame_sets=sets)


class SizedFrameScorer(probe.FrameScorer):
    def sized(self, frames, height):
        from PIL import Image
        out = []
        for f in frames:
            if sha(f['path']) != f['sha256']:
                raise ValueError('Frame changed: ' + f['path'])
            with Image.open(f['path']) as im:
                out.append(im.convert('RGB').resize(rt.frame_size(*im.size, height), Image.Resampling.LANCZOS))
        return out


def tta_gate(gate, fsc):
    uid = read(gate / 'cohort.json')[0]
    case = gate / 'cases' / uid
    final = read(case / 'arms' / 'question_only.json')['final_input']
    frames = read(case / 'frames_u16.json')
    plain = fsc.letters(final, frames, fsc.images(frames))
    same = fsc.letters(final, frames, fsc.sized(frames, 252))
    hi = fsc.letters(final, frames, fsc.sized(frames, 364))
    rot = read(case / 'arms_rot' / 'qonly_r1.json')['final_input']
    r1 = fsc.letters(rot, frames, fsc.sized(frames, 252))
    checks = dict(sized_252_equals_anchor_path=max(abs(a - b) for a, b in zip(plain['raw'], same['raw'])) < 1e-3
                  and plain['tokens'] == same['tokens'],
                  h364_more_image_tokens=hi['image_tokens'] > plain['image_tokens'],
                  rotation_changes_prompt=rot['prompts'][0] != final['prompts'][0] and r1['tokens'] > 0,
                  finite=all(abs(x) < 1e4 for x in hi['raw'] + r1['raw']))
    value = dict(at=now(), passed=all(checks.values()), checks=checks, question_id=uid, anchor=plain, h364=hi, r1=r1,
                 benchmark_accuracy_used=False)
    write(gate / 'tta_gate.json', value)
    if not value['passed']:
        raise RuntimeError('TTA gate failed')


def work(out, shard, shards):
    clean.verify(out)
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
    fsc = SizedFrameScorer(scorer, processor)
    probe.frame_gate(gate, scorer, fsc)
    tta_gate(gate, fsc)
    mine = ids[shard::shards]
    for index, uid in enumerate(mine):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
              planned=len(mine), stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
        case = out / 'cases' / uid
        finals = {t: read(case / 'arms' / (f + '.json'))['final_input'] for t, f in TEXT_FILES.items()}
        frames = {k: read(case / f'frames_{k}.json') for k in ('u16', 'u8', 'pm4', 'pp4')}
        cache = {}
        value = dict(question_id=uid)
        sync()
        t0 = time.monotonic()
        for p in rt.PASSES:
            key, height = rt.pass_frames(p)
            if (key, height) not in cache:
                cache[(key, height)] = fsc.sized(frames[key], height)
            k = rt.rotation(p)
            for t in rt.TEXTS:
                final = finals[t] if k == 0 else read(case / 'arms_rot' / f'{t}_r{k}.json')['final_input']
                r = fsc.letters(final, frames[key], cache[(key, height)])
                r['shown_normalized'] = r['normalized']
                r['normalized'] = rt.map_back(r['normalized'], k)
                r['rotation'] = k
                value[f'{t}+{p}'] = r
        sync()
        value.update(seconds=time.monotonic() - t0, complete=True, at=now(),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(shard=shard, completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(mine), planned=len(mine),
                                         pid=os.getpid()))


def report(out):
    from script_core.reader_calibration import argmax
    results = {}
    for f in out.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        if r['question_id'] in results:
            raise ValueError('Question done twice')
        results[r['question_id']] = r
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=rt.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: {a: results[u][a]['normalized'] for a in rt.SCORED_ARMS} for u in ids}
        value.update(rt.evaluate(scores, gold, cohorts['dev'], cohorts['rest']))
    if results:
        agree = {'questions': 0, 'qonly+u16_h252': 0, 'full+u16_h252': 0}
        for u, r in results.items():
            prior = read(next(iter(FRAME_CLEAN.glob(f'shards/s*/runs/{u}/scores.json'))))
            agree['questions'] += 1
            for arm, key in (('qonly+u16_h252', 'qonly+F'), ('full+u16_h252', 'full+F')):
                agree[arm] += argmax(r[arm]['normalized']) == argmax(prior[key]['normalized'])
        value['anchor_agreement_with_frame_clean'] = agree
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in rt.SCORED_ARMS}
        value['mean_image_tokens'] = {a: sum(r[a]['image_tokens'] for r in rs) / len(rs) for a in rt.SCORED_ARMS}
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
        clean.ENTRY = ENTRY
        clean.supervise(out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
