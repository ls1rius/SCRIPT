"""32B reader on the verified LaViLa captions (margins from caption-verify-7b, no new verification).

Arms (letter scoring, 32B via run_reader_32b.Reader32 on 3 GPUs; frames = uniform 16 at height 364):
  full, ver60, ver40, rnd60, rnd40     text only, same unit selections as caption-verify-7b
  full+F_h364, ver60+F_h364, ver40+F_h364
Rebuilt inputs must equal those scored by the 7B run (token count checked per question in the gate).
Pre-registered: ver60 vs rnd60 and ver60 vs full (text only), ver60+F_h364 vs qonly+F_h364 (reader-32b-plus);
Rest-200 >= 4 and p < .05.
  prepare / supervise --gpu 0123 / report
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_32b_plus as plus
from script import run_reader_narration as narr
from script import run_caption_verify as cv
from script import run_caption_32b as c32
from script import run_frame_clean as clean
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_verify_32b.py'
VERSION = 'caption-verify-32b-reader-v2-adaptive-split'
VER = clean.WORK / 'caption-verify-7b-500-20261129-r1'
PLUS = clean.WORK / 'reader-32b-plus-500-20261128-r1'
SPECS = {'full': ('full', False), 'ver60': ('ver60', False), 'ver40': ('ver40', False), 'rnd60': ('rnd60', False),
         'rnd40': ('rnd40', False), 'full+F_h364': ('full', True), 'ver60+F_h364': ('ver60', True),
         'ver40+F_h364': ('ver40', True)}
ARMS = tuple(SPECS)


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(VER / 'report.json').get('complete'):
        raise ValueError('caption-verify-7b not complete')
    ids = read(VER / 'cohort.json')
    out.mkdir(parents=True)
    for uid in ids:
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        data = read(VER / 'cases' / uid / 'rows.json')
        rows, units = data['rows'], [tuple(u) for u in data['units']]
        sc = read(next(iter(VER.glob(f'shards/s0/runs/{uid}/scores.json'))))
        sel = cv.selections(units, sc['margins'], uid)
        original = read(VER / 'cases' / uid / 'original_qa.json')
        for name in ('full', 'ver60', 'ver40', 'rnd60', 'rnd40'):
            final = pc.reader_input(original, cv.rebuild(rows, sel[name]))
            write(case / 'arms' / f'{name}.json', dict(final_input=final, units=len(sel[name]), tokens_7b=sc[name]['tokens']))
        shutil.copyfile(r32.PARENT / 'cases' / uid / 'frames_u16.json', case / 'frames_u16.json')
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(VER / name, out / name)
    write(out / 'experiment.json', dict(version=VERSION, created_at=now(), entry=ENTRY, planned=len(ids),
          arms={a: list(v) for a, v in SPECS.items()}, margins_from=str(VER), reader=str(r32.MODEL),
          criterion='Rest-200 >= 4 more correct and exact McNemar p < .05',
          cautions=['the 500 questions were analysed before; the keep fraction 60 was chosen on Dev by the 7B run'],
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


def work(out):
    clean.verify(out)
    narr.configure('32b')
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    t0 = time.monotonic()
    leases = [int(x) for x in os.environ['VIDEOAGENT_LEASES_MIB'].split(',')]
    max_memory = {i: f'{(m - c32.WEIGHT_MARGIN_MIB) // 1024}GiB' for i, m in enumerate(leases)}
    reader = r32.Reader32(max_memory, device_map='sequential')
    torch = reader.torch
    reserved = [narr.reserve_headroom_one(torch, i, m) for i, m in enumerate(leases)]
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), load_seconds=time.monotonic() - t0, reserved_mib=reserved))
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        arms = {n: read(case / 'arms' / f'{n}.json') for n in ('full', 'ver60', 'ver40', 'rnd60', 'rnd40')}
        frames = read(case / 'frames_u16.json')
        imgs = plus.sized(frames, 364)
        value = dict(question_id=uid)
        s = time.monotonic()
        for arm, (t, with_frames) in SPECS.items():
            value[arm] = reader.letters_of(arms[t]['final_input'], frames, imgs if with_frames else [])
            if not with_frames and value[arm]['tokens'] != arms[t]['tokens_7b']:
                raise RuntimeError(f'Token count differs from the 7B run for {uid} {arm}')
        if index == 0:
            ref = read(r32.FRAME_CLEAN.parent / 'reader-32b-500-20261128-r2' / 'shards' / 's0' / 'runs' / uid / 'scores.json')['full']
            d = max(abs(x - y) for x, y in zip(value['full']['raw'], ref['raw']))
            ok = d < 0.1 and rc.argmax(value['full']['normalized']) == rc.argmax(ref['normalized'])
            write(folder / 'gate.json', dict(at=now(), passed=ok, full_vs_reader32b_r2_diff=d))
            if not ok:
                raise RuntimeError('Gate failed: full differs from reader-32b r2')
        value.update(seconds=time.monotonic() - s, complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results), complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        pred['qonly+F_h364 (32b-plus)'] = {u: rc.argmax(read(PLUS / 'shards' / 's0' / 'runs' / u / 'scores.json')['qonly+F_h364']['normalized']) for u in ids}
        value['correct'] = {a: {g: sum(p[u] == int(gold[u]) for u in us) for g, us in groups.items()} for a, p in pred.items()}
        comps = [('ver60', 'rnd60'), ('ver60', 'full'), ('ver40', 'rnd40'), ('ver60+F_h364', 'qonly+F_h364 (32b-plus)'),
                 ('ver40+F_h364', 'qonly+F_h364 (32b-plus)'), ('full+F_h364', 'qonly+F_h364 (32b-plus)'), ('ver60+F_h364', 'full+F_h364')]
        value['comparisons'] = []
        for a, b in comps:
            r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=f'{a} vs {b}', helps_on_rest=helps(r['rest']), **r))
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('prepare', 'report', 'work'):
        sub.add_parser(c).add_argument('--out', type=Path, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True); v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out), indent=1))
    elif a.cmd == 'work':
        work(out)
    elif a.cmd == 'supervise':
        narr.configure('32b')
        c32.ENTRY = ENTRY
        c32.MAX_PER_GPU_MIB = 90112          # one free card may hold the whole 32B model
        c32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
