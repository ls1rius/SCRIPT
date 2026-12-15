"""Ceiling probe: official Ego4D human narrations as the text memory, with and without frames, 7B or 32B reader.

Question: once a reader sees frames, is there still room for a better text memory? Human narrations are the
upper reference (EgoSchema questions were written from them, so this is a ceiling, not a deployable input).

Arms (letter scoring as in run_reader_32b; human text = narration replay human_both final input, same head):
  human            narrations only (7B generated answer was 397/500 in the narration replay)
  human+F          narrations + uniform 16 frames, height 252
  human+F_h364     narrations + the same 16 frames at height 364
  qonly+F_h364     anchor: question + 16 frames at 364 (must reproduce reader-32b-plus for 32B, reader-tta for 7B)

The model (7b / 32b) is fixed at prepare time (experiment.json); loader, message layout and scoring are
script/run_reader_32b.Reader32 with the model path / GPU count set from it. One root per model.

  prepare --model 7b|32b / supervise --gpu 0123 / report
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
from script import run_reader_32b as r32
from script import run_reader_32b_plus as plus
from script import run_frame_clean as clean
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_reader_narration.py'
VERSION = 'reader-narration-ceiling-v1'
NARR = clean.WORK / 'ego4d-official-narrations' / 'reader-replay-500'
PARENT = r32.PARENT
MODELS = {'7b': dict(path=r32.MODEL_7B, gpus=1, per_gpu='22GiB', lease=24576,
                     anchor=(plus.TTA, 'qonly+u16_h364')),
          '32b': dict(path=r32.MODEL, gpus=3, per_gpu='23GiB', lease=28672,
                      anchor=(clean.WORK / 'reader-32b-plus-500-20261128-r1', 'qonly+F_h364'))}
SPECS = {'human': ('human', None), 'human+F': ('human', 252), 'human+F_h364': ('human', 364),
         'qonly+F_h364': ('qonly', 364)}
ARMS = tuple(SPECS)


def configure(model):
    m = MODELS[model]
    r32.MODEL, r32.GPU_COUNT, r32.PER_GPU, r32.LEASE_MIB = m['path'], m['gpus'], m['per_gpu'], m['lease']
    r32.ENTRY = ENTRY


def prepare(out, model, exclude=()):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(PARENT / 'cohort.json')
    if read(NARR / 'cohort.json') != ids:
        raise ValueError('Narration replay cohort differs')
    done = set()
    for root in exclude:
        if read(root / 'experiment.json')['model'] != model:
            raise ValueError('Excluded root uses another model')
        done |= {read(f)['question_id'] for f in root.glob('shards/s0/runs/*/scores.json')}
    ids = [u for u in ids if u not in done]
    out.mkdir(parents=True)
    for uid in ids:
        src, case = PARENT / 'cases' / uid, out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        shutil.copyfile(src / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
        human = read(NARR / 'cases' / uid / 'arms' / 'human_both.json')
        q = read(src / 'arms' / 'question_only.json')['final_input']
        if human['final_input']['head'] != q['head']:
            raise ValueError('Reader head differs for ' + uid)
        write(case / 'arms' / 'human_both.json', dict(final_input=human['final_input'],
                                                       source=str(NARR / 'cases' / uid / 'arms' / 'human_both.json')))
        shutil.copyfile(src / 'frames_u16.json', case / 'frames_u16.json')
        shutil.copyfile(src / 'question.json', case / 'question.json')
    for name in ('cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(PARENT / name, out / name)
    write(out / 'cohort.json', ids)
    m = MODELS[model]
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, model=model, model_path=str(m['path']),
        gpus=m['gpus'], per_gpu=m['per_gpu'], lease_mib=m['lease'], planned=len(ids),
        continues=[str(r) for r in exclude], excluded_done=len(done),
        headroom='after loading, each GPU reserves (lease - in use - 1536 MiB) in the PyTorch cache so other '
                 'processes cannot take it (added after the r1 OOM caused by other projects growing)',
        arms={a: list(v) for a, v in SPECS.items()}, narration_source=str(NARR),
        anchor=dict(arm='qonly+F_h364', must_match=f"{m['anchor'][0]} [{m['anchor'][1]}]"),
        criterion='descriptive ceiling probe; comparisons reported with exact McNemar, no success criterion',
        cautions=['EgoSchema questions were generated from these narrations: an upper reference, not deployable',
                  'the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  '7B loaded through the same transformers path as 32B (single GPU), not the project backend'],
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), model=model)


def reserve_headroom(torch, lease_mib, margin_mib=1536):
    """Hold the rest of each lease in the caching allocator (freed tensors stay reserved; no empty_cache)."""
    out = []
    for i in range(torch.cuda.device_count()):
        used = torch.cuda.memory_reserved(i) // 2 ** 20
        want = max(0, lease_mib - margin_mib - used)
        if want:
            x = torch.empty(want * 2 ** 20, dtype=torch.uint8, device=f'cuda:{i}')
            del x
        out.append(dict(device=i, before_mib=used, added_mib=want, reserved_mib=torch.cuda.memory_reserved(i) // 2 ** 20))
    return out


def reserve_headroom_one(torch, device, lease_mib, margin_mib=1536):
    """Best effort: hold the rest of the lease in the caching allocator; halve the request on OOM, never fail."""
    used = torch.cuda.memory_reserved(device) // 2 ** 20
    want = max(0, lease_mib - margin_mib - used)
    got = 0
    while want >= 256:
        try:
            x = torch.empty(want * 2 ** 20, dtype=torch.uint8, device=f'cuda:{device}')
            del x
            got = want
            break
        except torch.OutOfMemoryError:
            want //= 2
    return dict(device=device, before_mib=used, added_mib=got, reserved_mib=torch.cuda.memory_reserved(device) // 2 ** 20)


def anchor_scores(model, uid):
    root, key = MODELS[model]['anchor']
    f = next(iter(root.glob(f'shards/s*/runs/{uid}/scores.json')))
    return read(f)[key]


def work(out):
    clean.verify(out)
    model = read(out / 'experiment.json')['model']
    configure(model)
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    t0 = time.monotonic()
    reader = r32.Reader32()
    torch = reader.torch
    reserved = reserve_headroom(torch, MODELS[model]['lease'])
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), model=model, load_seconds=time.monotonic() - t0,
                                      reserved_mib=reserved,
                                      device_map={k: str(v) for k, v in reader.model.hf_device_map.items()}))
    ids = read(out / 'cohort.json')
    # gate: technical checks of run_reader_32b on question 0, then the anchor of question 0 reproduces its source
    gate_case = folder / 'gate_case'
    (gate_case / 'cases').mkdir(parents=True)
    shutil.copytree(out / 'cases' / ids[0], gate_case / 'cases' / ids[0])
    shutil.copyfile(out / 'cases' / ids[0] / 'frames_u16.json', gate_case / 'cases' / ids[0] / 'frames.json')
    write(gate_case / 'cohort.json', [ids[0]])
    if model == '32b':
        r32.gate(gate_case, reader)
    case0 = out / 'cases' / ids[0]
    f0 = read(case0 / 'frames_u16.json')
    a0 = reader.letters_of(read(case0 / 'arms' / 'question_only.json')['final_input'], f0, plus.sized(f0, 364))
    prior = anchor_scores(model, ids[0])
    diff = max(abs(x - y) for x, y in zip(a0['raw'], prior['raw']))
    checks = dict(anchor_reproduces=diff < 0.1 and rc.argmax(a0['normalized']) == rc.argmax(prior['normalized']),
                  same_image_tokens=a0['image_tokens'] == prior['image_tokens'])
    write(folder / 'gate_anchor.json', dict(at=now(), passed=all(checks.values()), checks=checks, max_abs_diff=diff,
                                            anchor=a0, prior_raw=prior['raw']))
    if not all(checks.values()):
        raise RuntimeError('Anchor gate failed')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        finals = dict(human=read(case / 'arms' / 'human_both.json')['final_input'],
                      qonly=read(case / 'arms' / 'question_only.json')['final_input'])
        frames = read(case / 'frames_u16.json')
        imgs = {252: reader.images(frames), 364: plus.sized(frames, 364)}
        value = dict(question_id=uid)
        s = time.monotonic()
        for arm, (t, height) in SPECS.items():
            value[arm] = reader.letters_of(finals[t], frames, imgs[height] if height else [])
        value.update(seconds=time.monotonic() - s, complete=True, at=now(),
                     peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())])
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids),
                                         pid=os.getpid()))


def report(out):
    exp = read(out / 'experiment.json')
    results = {}
    roots = [Path(r) for r in exp.get('continues', [])] + [out]
    for root in roots:
        for f in root.glob('shards/s0/runs/*/scores.json'):
            r = read(f)
            if r['question_id'] in results:
                raise ValueError('Question done twice')
            results[r['question_id']] = r
    ids = read(PARENT / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, model=exp['model'], roots=[str(r) for r in roots],
                 planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if results:
        value['anchor_agreement'] = sum(rc.argmax(results[u]['qonly+F_h364']['normalized']) ==
                                        rc.argmax(anchor_scores(exp['model'], u)['normalized']) for u in results)
        rs = list(results.values())
        value['mean_seconds'] = sum(r['seconds'] for r in rs) / len(rs)
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in ARMS}
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()}
                            for a in ARMS}
        comps = [('human+F vs human', pred['human+F'], pred['human']),
                 ('human+F_h364 vs human+F', pred['human+F_h364'], pred['human+F']),
                 ('human+F_h364 vs qonly+F_h364', pred['human+F_h364'], pred['qonly+F_h364']),
                 ('human vs qonly+F_h364', pred['human'], pred['qonly+F_h364'])]
        value['comparisons'] = []
        for name, a, b in comps:
            r = {g: paired(a, b, us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=name, helps_on_rest=helps(r['rest']), **r))
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', type=Path, required=True); p.add_argument('--model', choices=tuple(MODELS), required=True)
    p.add_argument('--exclude', type=Path, nargs='*', default=[])
    for c in ('report', 'work'):
        sub.add_parser(c).add_argument('--out', type=Path, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True)
    v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out, a.model, [x.resolve() for x in a.exclude]), indent=1))
    elif a.cmd == 'work':
        work(out)
    elif a.cmd == 'supervise':
        configure(read(out / 'experiment.json')['model'])
        r32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
