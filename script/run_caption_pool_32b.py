"""32B reader on the pooled, verified captions of caption-pool-7b r1 (no new verification, same selections).

Arms (letter scoring; frames = uniform 16 at height 364):
  pool_la_all, pool_la_ver108, pool_la_rnd108           text only (L LaViLa + A 7B captions)
  pool_la_ver108+F_h364, pool_la_all+F_h364
  Rest-200 only: pool_lab_ver108, pool_lab_ver108+F_h364 (adds B, the 32B captions)
References (same 32B reader): LaViLa full 316, lav ver60 321 (caption-verify-32b), qonly+F_h364 378 (reader-32b-plus).
Pre-registered: pool_la_ver108+F_h364 vs qonly+F_h364 (does pooled verified text add to frames) and
pool_la_ver108 vs ver60 (32B); Rest: pool_lab_ver108+F_h364 vs qonly+F_h364. Rest-200 >= 4 and p < .05.
  prepare / supervise --gpu 0123 / report
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_32b_plus as plus
from script import run_reader_narration as narr
from script import run_caption_32b as c32
from script import run_caption_pool as cp
from script import run_frame_clean as clean
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_pool_32b.py'
VERSION = 'caption-pool-32b-reader-v1'
POOL1 = clean.WORK / 'caption-pool-7b-500-20261130-r1'
PLUS = clean.WORK / 'reader-32b-plus-500-20261128-r1'
V32 = clean.WORK / 'caption-verify-32b-500-20261129-r2'
SPECS = {'pool_la_all': ('pool_la_all', False), 'pool_la_ver108': ('pool_la_ver108', False),
         'pool_la_rnd108': ('pool_la_rnd108', False), 'pool_la_ver108+F_h364': ('pool_la_ver108', True),
         'pool_la_all+F_h364': ('pool_la_all', True)}
SPECS_REST = {'pool_lab_ver108': ('pool_lab_ver108', False), 'pool_lab_ver108+F_h364': ('pool_lab_ver108', True)}


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(POOL1 / 'cohort.json')
    out.mkdir(parents=True)
    for uid in ids:
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        pool = read(POOL1 / 'cases' / uid / 'pool.json')
        sc = read(POOL1 / 'shards' / 's0' / 'runs' / uid / 'scores.json')
        margin = {u['key']: m for u, m in zip(pool['units']['L'], pool['margins_L'])}
        margin.update(sc['margins'])
        sel = cp.selections(pool, margin, uid)
        original = read(POOL1 / 'cases' / uid / 'original_qa.json')
        for name in {t for t, _ in list(SPECS.values()) + list(SPECS_REST.values())}:
            if name in sel:
                final = pc.reader_input(original, cp.build_rows(pool['sources'], sel[name]))
                write(case / 'arms' / f'{name}.json', dict(final_input=final, units=len(sel[name]), tokens_7b=sc[name]['tokens']))
        shutil.copyfile(r32.PARENT / 'cases' / uid / 'frames_u16.json', case / 'frames_u16.json')
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(POOL1 / name, out / name)
    write(out / 'experiment.json', dict(version=VERSION, created_at=now(), entry=ENTRY, planned=len(ids),
          arms=list(SPECS), arms_rest_only=list(SPECS_REST), selections_from=str(POOL1), reader=str(r32.MODEL),
          criterion='Rest-200 >= 4 more correct and exact McNemar p < .05',
          cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout'],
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
    leases = [int(x) for x in os.environ['VIDEOAGENT_LEASES_MIB'].split(',')]
    reader = r32.Reader32({i: f'{(m - c32.WEIGHT_MARGIN_MIB) // 1024}GiB' for i, m in enumerate(leases)}, device_map='sequential')
    reserved = [narr.reserve_headroom_one(reader.torch, i, m) for i, m in enumerate(leases)]
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), leases_mib=leases, reserved_mib=reserved))
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        frames = read(case / 'frames_u16.json')
        imgs = plus.sized(frames, 364)
        value = dict(question_id=uid)
        s = time.monotonic()
        for arm, (t, with_frames) in {**SPECS, **SPECS_REST}.items():
            f = case / 'arms' / f'{t}.json'
            if not f.exists():
                continue
            a = read(f)
            value[arm] = reader.letters_of(a['final_input'], frames, imgs if with_frames else [])
            if not with_frames and value[arm]['tokens'] != a['tokens_7b']:
                raise RuntimeError(f'Token count differs from the 7B run for {uid} {arm}')
        if index == 0:
            ref = read(PLUS / 'shards' / 's0' / 'runs' / uid / 'scores.json')['qonly+F_h364']
            q = read(r32.PARENT / 'cases' / uid / 'arms' / 'question_only.json')['final_input']
            mine = reader.letters_of(q, frames, imgs)
            d = max(abs(x - y) for x, y in zip(mine['raw'], ref['raw']))
            write(folder / 'gate.json', dict(at=now(), passed=d < 0.1, anchor_diff_vs_32b_plus=d))
            if d >= 0.1:
                raise RuntimeError('Gate failed')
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
        rest = cohorts['rest']
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in SPECS}
        pred['qonly+F_h364 (ref)'] = {u: rc.argmax(read(PLUS / 'shards' / 's0' / 'runs' / u / 'scores.json')['qonly+F_h364']['normalized']) for u in ids}
        for a in ('full', 'ver60'):
            pred[f'lav_{a} (ref)'] = {u: rc.argmax(read(V32 / 'shards' / 's0' / 'runs' / u / 'scores.json')[a]['normalized']) for u in ids}
        value['correct'] = {a: {g: sum(p[u] == int(gold[u]) for u in us) for g, us in groups.items()} for a, p in pred.items()}
        pr = {a: {u: rc.argmax(results[u][a]['normalized']) for u in rest} for a in SPECS_REST}
        value['correct_rest_only'] = {a: sum(p[u] == int(gold[u]) for u in rest) for a, p in pr.items()}
        value['comparisons'] = []
        for a, b in (('pool_la_ver108+F_h364', 'qonly+F_h364 (ref)'), ('pool_la_all+F_h364', 'qonly+F_h364 (ref)'),
                     ('pool_la_ver108', 'lav_ver60 (ref)'), ('pool_la_ver108', 'pool_la_rnd108'), ('pool_la_all', 'lav_full (ref)'),
                     ('pool_la_ver108', 'qonly+F_h364 (ref)')):
            r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=f'{a} vs {b}', helps_on_rest=helps(r['rest']), **r))
        for a, b in (('pool_lab_ver108+F_h364', 'qonly+F_h364 (ref)'), ('pool_lab_ver108', 'pool_la_ver108'), ('pool_lab_ver108', 'qonly+F_h364 (ref)')):
            r = dict(rest=paired(pr[a], pred[b], rest, gold))
            value['comparisons'].append(dict(name=f'{a} vs {b} (Rest only)', helps_on_rest=helps(r['rest']), **r))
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
        narr.configure('32b'); c32.ENTRY = ENTRY; c32.MAX_PER_GPU_MIB = 90112; c32.SLACK_MIB = 8192
        c32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
