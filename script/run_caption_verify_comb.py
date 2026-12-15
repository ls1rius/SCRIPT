"""Verification margin + in-clip frequency: does combining the two correctness signals select better lines?

No new verification: margins from caption-verify-7b. Frequency (support) of a (line, second) unit = number of
units of the clip whose line has the same object head (verb when it has no object; rule split of
script_core.unit_stats, no model, no question). Combined = mean of the within-question ranks of margin and support.

Reader: 7B, text only, letter scoring (run_reader_32b.Reader32 with the 7B path). Arms:
  full; ver40/ver60 (must reproduce caption-verify-7b); sup40/sup60; comb40/comb60; rnd40/rnd60 (same as before)
Pre-registered: comb_q vs ver_q and comb_q vs rnd_q, q in (40, 60); Rest-200 >= 4 and p < .05 (4 comparisons).
  prepare / supervise --gpu 0123 / report
"""
import argparse, json, os, shutil, sys, time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_narration as narr
from script import run_caption_verify as cv
from script import run_frame_clean as clean
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core import unit_stats as us
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_verify_comb.py'
VERSION = 'caption-verify-plus-frequency-7b-v1'
VER = clean.WORK / 'caption-verify-7b-500-20261129-r1'
QS = (40, 60)
ARMS = ('full',) + tuple(f'{k}{q}' for k in ('ver', 'sup', 'comb', 'rnd') for q in QS)


def ranks(values):
    """0 = highest value; ties share the mean rank; scaled to [0, 1)."""
    order = sorted(range(len(values)), key=lambda k: -values[k])
    out, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in order[i:j + 1]:
            out[k] = (i + j) / 2 / len(values)
        i = j + 1
    return out


def supports(rows, units):
    ru = [us.row_units(r) for r in rows]
    key = [x['object'] or ('v:' + x['verb'] if x['verb'] else None) for x in ru]
    count = Counter(key[i] for i, _ in units if key[i])
    return [count[key[i]] if key[i] else 1 for i, _ in units]


def select(units, margins, sup, uid):
    base = cv.selections(units, margins, uid)
    out = {a: base[a] for a in ('full', 'ver40', 'ver60', 'rnd40', 'rnd60')}
    rm, rs = ranks(margins), ranks(sup)
    scores = dict(sup=[-x for x in rs], comb=[-(a + b) for a, b in zip(rm, rs)])
    for name, sc in scores.items():
        order = sorted(range(len(units)), key=lambda k: (-sc[k], -margins[k], k))    # ties -> higher margin
        for q in QS:
            out[f'{name}{q}'] = {units[k] for k in order[:max(1, round(len(units) * q / 100))]}
    return out


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(VER / 'cohort.json')
    out.mkdir(parents=True)
    overlap = {q: [] for q in QS}
    for uid in ids:
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        data = read(VER / 'cases' / uid / 'rows.json')
        rows, units = data['rows'], [tuple(u) for u in data['units']]
        sc = read(VER / 'shards' / 's0' / 'runs' / uid / 'scores.json')
        sup = supports(rows, units)
        sel = select(units, sc['margins'], sup, uid)
        original = read(VER / 'cases' / uid / 'original_qa.json')
        for a in ARMS:
            write(case / 'arms' / f'{a}.json', dict(final_input=pc.reader_input(original, cv.rebuild(rows, sel[a])),
                                                    units=len(sel[a])))
        for q in QS:
            overlap[q].append(len(sel[f'comb{q}'] & sel[f'ver{q}']) / len(sel[f'ver{q}']))
        write(case / 'support.json', dict(support=sup))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(VER / name, out / name)
    write(out / 'experiment.json', dict(version=VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(ARMS),
          margins_from=str(VER), mean_overlap_comb_ver={q: sum(v) / len(v) for q, v in overlap.items()},
          criterion='comb_q vs ver_q and vs rnd_q, q in (40, 60); Rest-200 >= 4 and exact McNemar p < .05; uncorrected',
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
    return dict(questions=len(ids), mean_overlap_comb_ver={q: round(sum(v) / len(v), 3) for q, v in overlap.items()})


def work(out):
    clean.verify(out)
    narr.configure('7b')
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    reader = r32.Reader32()
    narr.reserve_headroom(reader.torch, r32.LEASE_MIB)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        value = dict(question_id=uid)
        s = time.monotonic()
        for a in ARMS:
            value[a] = reader.letters_of(read(out / 'cases' / uid / 'arms' / f'{a}.json')['final_input'], [], [])
        if index == 0:
            prior = read(VER / 'shards' / 's0' / 'runs' / uid / 'scores.json')
            d = max(abs(x - y) for a in ('full', 'ver40', 'ver60', 'rnd40', 'rnd60')
                    for x, y in zip(value[a]['raw'], prior[a]['raw']))
            write(folder / 'gate.json', dict(at=now(), passed=d < 0.1, max_diff_vs_caption_verify_7b=d))
            if d >= 0.1:
                raise RuntimeError('Gate failed: shared arms differ from caption-verify-7b')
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
        value['agreement_with_caption_verify_7b'] = {a: sum(pred[a][u] == rc.argmax(
            read(VER / 'shards' / 's0' / 'runs' / u / 'scores.json')[a]['normalized']) for u in ids)
            for a in ('full', 'ver40', 'ver60', 'rnd40', 'rnd60')}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us_) for g, us_ in groups.items()} for a in ARMS}
        value['comparisons'] = []
        for q in QS:
            for a, b in ((f'comb{q}', f'ver{q}'), (f'comb{q}', f'rnd{q}'), (f'sup{q}', f'rnd{q}'), (f'comb{q}', 'full')):
                r = {g: paired(pred[a], pred[b], us_, gold) for g, us_ in groups.items()}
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
        narr.configure('7b'); r32.ENTRY = ENTRY
        r32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
