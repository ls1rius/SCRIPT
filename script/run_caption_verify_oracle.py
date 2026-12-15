"""Upper bound of "delete wrong caption lines": an oracle verifier built from the official human narrations.

Oracle score of a LaViLa (line, second) unit = fraction of its content words (stemmed, stop words removed) found in
human narration lines within +-10 s (exact word match; ties -> higher 7B verification margin). The oracle only
deletes LaViLa units; it never adds or rewrites text. Uses human narrations, so this is a ceiling, not a method.

Reader: 7B text only. Arms: full, ver40, ver60 (reproduce caption-verify-7b), orc40, orc60, orc20,
orc_all (every unit whose content words are all confirmed; at least one unit kept).
  prepare / supervise --gpu 0123 / report
"""
import argparse, json, os, re, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_narration as narr
from script import run_caption_verify as cv
from script import run_frame_clean as clean
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core.frame_clean import paired
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_verify_oracle.py'
VERSION = 'caption-verify-oracle-ceiling-7b-v1'
VER = clean.WORK / 'caption-verify-7b-500-20261129-r1'
NARR = narr.NARR
ARMS = ('full', 'ver40', 'ver60', 'orc60', 'orc40', 'orc20', 'orc_all')
STOP = set('c a an the of to and in on with his her their its from into onto at by for is are up down off out over '
           'back around it them this that another other some one two left right hand hands while then x y o man woman '
           'person'.split())


def words(text):
    return {re.sub(r'(ing|es|s|ed)$', '', w) for w in re.findall(r'[a-z]+', text.lower()) if w not in STOP and len(w) > 2}


def oracle_scores(rows, units, human_rows):
    hum = [(r['intervals'][0][0], words(r['text'])) for r in human_rows]
    out = []
    for i, s in units:
        ws = words(rows[i]['text'])
        near = set().union(set(), *[w for t, w in hum if abs(t - s) <= 10])
        out.append(len(ws & near) / len(ws) if ws else 0.0)
    return out


def select(units, margins, orc, uid):
    base = cv.selections(units, margins, uid)
    out = {a: base[a] for a in ('full', 'ver40', 'ver60')}
    order = sorted(range(len(units)), key=lambda k: (-orc[k], -margins[k], k))
    for q in (60, 40, 20):
        out[f'orc{q}'] = {units[k] for k in order[:max(1, round(len(units) * q / 100))]}
    out['orc_all'] = {units[k] for k in range(len(units)) if orc[k] >= 1.0} or {units[order[0]]}
    return out


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(VER / 'cohort.json')
    out.mkdir(parents=True)
    kept = {a: [] for a in ARMS}
    for uid in ids:
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        data = read(VER / 'cases' / uid / 'rows.json')
        rows, units = data['rows'], [tuple(u) for u in data['units']]
        sc = read(VER / 'shards' / 's0' / 'runs' / uid / 'scores.json')
        human = read(NARR / 'cases' / uid / 'arms' / 'human_both.json')['rows']
        sel = select(units, sc['margins'], oracle_scores(rows, units, human), uid)
        original = read(VER / 'cases' / uid / 'original_qa.json')
        for a in ARMS:
            write(case / 'arms' / f'{a}.json', dict(final_input=pc.reader_input(original, cv.rebuild(rows, sel[a])),
                                                    units=len(sel[a])))
            kept[a].append(len(sel[a]))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(VER / name, out / name)
    write(out / 'experiment.json', dict(version=VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(ARMS),
          mean_units={a: sum(v) / len(v) for a, v in kept.items()}, margins_from=str(VER), narrations=str(NARR),
          cautions=['oracle uses the official human narrations: a ceiling for deletion-only filtering, not a method',
                    'exact stemmed word match; synonyms are not credited',
                    'the 500 questions were analysed before; diagnostic, not an unseen holdout'],
          failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), mean_units={a: round(sum(v) / len(v), 1) for a, v in kept.items()})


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
        for a in ARMS:
            value[a] = reader.letters_of(read(out / 'cases' / uid / 'arms' / f'{a}.json')['final_input'], [], [])
        if index == 0:
            prior = read(VER / 'shards' / 's0' / 'runs' / uid / 'scores.json')
            d = max(abs(x - y) for a in ('full', 'ver40', 'ver60') for x, y in zip(value[a]['raw'], prior[a]['raw']))
            write(folder / 'gate.json', dict(at=now(), passed=d < 0.1, max_diff_vs_caption_verify_7b=d))
            if d >= 0.1:
                raise RuntimeError('Gate failed')
        value.update(complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid)), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results), complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        value['mean_tokens'] = {a: sum(results[u][a]['tokens'] for u in ids) / len(ids) for a in ARMS}
        value['comparisons'] = []
        for a, b in (('orc60', 'ver60'), ('orc40', 'ver40'), ('orc40', 'full'), ('orc20', 'full'), ('orc_all', 'full')):
            r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=f'{a} vs {b}', **r))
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
