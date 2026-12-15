"""Reader scale follow-up with Qwen2.5-VL-32B: can a stronger reader use more / sharper frames, and does the SCRIPT
filter (kept_time) help it? Same loader, message layout, letter scoring and leases as script/run_reader_32b.py
(imported unchanged); only the arms differ.

Arms (8 forward passes per question):
  qonly+F, full+F             anchors, uniform 16 frames at height 252 (must reproduce reader-32b r2)
  qonly+F_h364, full+F_h364   same 16 seconds at height 364 (about native for the 360-high source frames)
  qonly+F32, full+F32         uniform 32 frames at height 252
  kept, kept+F                SCRIPT Q4+ kept_time captions, without / with the uniform 16 frames

Pre-registered comparisons (helps = Rest-200 >= 4 more correct and exact McNemar p < .05, uncorrected):
  1 resolution   *_h364 vs anchor (qonly, full)
  2 frame count  *F32 vs anchor (qonly, full)
  3 SCRIPT       kept vs full (no frames), kept+F vs full+F
  4 scale        32B vs 7B for kept, kept+F (7B from frame-clean) and *_h364 (7B from reader-tta)

  prepare / supervise --gpu 0123 / report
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
from script import run_frame_sim as rfs
from script import run_frame_clean as clean
from script_core import frame_probe as fp
from script_core import reader_calibration as rc
from script_core import reader_tta as rt
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_reader_32b_plus.py'
VERSION = 'reader-scale-32b-frames-and-script-v1'
PARENT = r32.PARENT                               # reader-tta (inputs)
R2 = clean.WORK / 'reader-32b-500-20261128-r2'
TTA = clean.WORK / 'reader-tta-500-20261128-r1'
TEXT_FILES = dict(qonly='question_only', full='full180_time', kept='kept_time')
SPECS = {'qonly+F': ('qonly', 'u16', 252), 'full+F': ('full', 'u16', 252),
         'qonly+F_h364': ('qonly', 'u16', 364), 'full+F_h364': ('full', 'u16', 364),
         'qonly+F32': ('qonly', 'u32', 252), 'full+F32': ('full', 'u32', 252),
         'kept': ('kept', None, None), 'kept+F': ('kept', 'u16', 252)}
ARMS = tuple(SPECS)
SEVEN_B = {'kept': (r32.FRAME_CLEAN, 'kept'), 'kept+F': (r32.FRAME_CLEAN, 'kept+F'),
           'qonly+F': (r32.FRAME_CLEAN, 'qonly+F'), 'full+F': (r32.FRAME_CLEAN, 'full+F'),
           'qonly+F_h364': (TTA, 'qonly+u16_h364'), 'full+F_h364': (TTA, 'full+u16_h364')}


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(R2 / 'report.json').get('complete'):
        raise ValueError('reader-32b r2 is not complete')
    ids = read(PARENT / 'cohort.json')
    out.mkdir(parents=True)
    for uid in ids:
        src, case = PARENT / 'cases' / uid, out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        for f in TEXT_FILES.values():
            shutil.copyfile(src / 'arms' / f'{f}.json', case / 'arms' / f'{f}.json')
        shutil.copyfile(src / 'frames_u16.json', case / 'frames_u16.json')
        write(case / 'frames_u32.json', rfs.frame_list(uid, fp.frame_times(32)))
        shutil.copyfile(src / 'question.json', case / 'question.json')
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(PARENT / name, out / name)
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms={a: list(v) for a, v in SPECS.items()},
        model=str(r32.MODEL), loader='script/run_reader_32b.Reader32 (unchanged)', parent=str(PARENT),
        anchors_must_match=str(R2), frames_u32=fp.frame_times(32),
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05; uncorrected',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'frame note says "sampled uniformly" (true for every arm)'],
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids))


def sized(frames, height):
    from PIL import Image
    out = []
    for f in frames:
        if sha(f['path']) != f['sha256']:
            raise ValueError('Frame changed: ' + f['path'])
        with Image.open(f['path']) as im:
            out.append(im.convert('RGB').resize(rt.frame_size(*im.size, height), Image.Resampling.LANCZOS))
    return out


def work(out):
    clean.verify(out)
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    t0 = time.monotonic()
    reader = r32.Reader32()
    torch = reader.torch
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), load_seconds=time.monotonic() - t0,
                                      device_map={k: str(v) for k, v in reader.model.hf_device_map.items()}))
    # gate: the same technical checks as r2, on this root's first question, then the anchors of that question
    # must reproduce r2 (letter log-probs within 0.05)
    gate_case = folder / 'gate_case'
    uid0 = read(out / 'cohort.json')[0]
    (gate_case / 'cases').mkdir(parents=True)
    shutil.copytree(out / 'cases' / uid0, gate_case / 'cases' / uid0)
    shutil.copyfile(out / 'cases' / uid0 / 'frames_u16.json', gate_case / 'cases' / uid0 / 'frames.json')
    write(gate_case / 'cohort.json', [uid0])
    r32.gate(gate_case, reader)
    prior = read(R2 / 'shards' / 's0' / 'runs' / uid0 / 'scores.json')
    finals0 = {t: read(out / 'cases' / uid0 / 'arms' / f'{f}.json')['final_input'] for t, f in TEXT_FILES.items()}
    f0 = read(out / 'cases' / uid0 / 'frames_u16.json')
    i0 = reader.images(f0)
    diffs = {a: max(abs(x - y) for x, y in zip(reader.letters_of(finals0[a.split('+')[0]], f0, i0)['raw'],
                                                prior[a]['raw'])) for a in ('qonly+F', 'full+F')}
    h = reader.letters_of(finals0['qonly'], f0, sized(f0, 364))
    checks = dict(anchors_reproduce_r2=all(d < 0.05 for d in diffs.values()),
                  sized_252_equals_anchor=sized(f0, 252)[0].size == i0[0].size,
                  h364_more_image_tokens=h['image_tokens'] > prior['qonly+F']['image_tokens'])
    write(folder / 'gate_plus.json', dict(at=now(), passed=all(checks.values()), checks=checks, max_abs_diff=diffs))
    if not all(checks.values()):
        raise RuntimeError('Plus gate failed')
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        finals = {t: read(case / 'arms' / f'{f}.json')['final_input'] for t, f in TEXT_FILES.items()}
        frames = {k: read(case / f'frames_{k}.json') for k in ('u16', 'u32')}
        cache = {}
        value = dict(question_id=uid)
        s = time.monotonic()
        for arm, (t, key, height) in SPECS.items():
            if key is None:
                value[arm] = reader.letters_of(finals[t], frames['u16'], [])
                continue
            if (key, height) not in cache:
                cache[(key, height)] = reader.images(frames[key]) if height == 252 else sized(frames[key], height)
            value[arm] = reader.letters_of(finals[t], frames[key], cache[(key, height)])
        value.update(seconds=time.monotonic() - s, complete=True, at=now(),
                     peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())])
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids),
                                         pid=os.getpid()))


def seven_scores(u):
    out = {}
    for arm, (root, key) in SEVEN_B.items():
        f = next(iter(root.glob(f'shards/s*/runs/{u}/scores.json')))
        out[arm] = read(f)[key]['normalized']
    return out


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if results:
        r2 = {u: read(R2 / 'shards' / 's0' / 'runs' / u / 'scores.json') for u in results}
        value['anchor_agreement_with_r2'] = {a: sum(rc.argmax(results[u][a]['normalized']) ==
                                                    rc.argmax(r2[u][a]['normalized']) for u in results)
                                             for a in ('qonly+F', 'full+F')}
        rs = list(results.values())
        value['mean_seconds'] = sum(r['seconds'] for r in rs) / len(rs)
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in ARMS}
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        p32 = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        seven = {u: seven_scores(u) for u in ids}
        p7 = {a: {u: rc.argmax(seven[u][a]) for u in ids} for a in SEVEN_B}
        count = lambda p: {g: sum(p[u] == int(gold[u]) for u in us) for g, us in groups.items()}
        value['correct_32b'] = {a: count(p32[a]) for a in ARMS}
        value['correct_7b'] = {a: count(p7[a]) for a in SEVEN_B}
        comps = []
        for t in ('qonly', 'full'):
            comps.append(('1_resolution', f'{t}+F_h364 vs {t}+F', p32[f'{t}+F_h364'], p32[f'{t}+F']))
            comps.append(('2_frame_count', f'{t}+F32 vs {t}+F', p32[f'{t}+F32'], p32[f'{t}+F']))
        r2full = {u: rc.argmax(read(R2 / 'shards' / 's0' / 'runs' / u / 'scores.json')['full']['normalized']) for u in ids}
        comps.append(('3_script_filter', 'kept vs full (no frames; full from r2)', p32['kept'], r2full))
        comps.append(('3_script_filter', 'kept+F vs full+F', p32['kept+F'], p32['full+F']))
        for a in ('kept', 'kept+F', 'qonly+F_h364', 'full+F_h364'):
            comps.append(('4_scale_32b_vs_7b', a, p32[a], p7[a]))
        value['comparisons'] = []
        for group, name, a, b in comps:
            r = {g: paired(a, b, us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(group=group, name=name, helps_on_rest=helps(r['rest']), **r))
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('prepare', 'report', 'work'):
        sub.add_parser(c).add_argument('--out', type=Path, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True)
    v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out), indent=1))
    elif a.cmd == 'work':
        work(out)
    elif a.cmd == 'supervise':
        r32.ENTRY = ENTRY                      # supervise spawns `<ENTRY> work --out <root>`
        r32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
