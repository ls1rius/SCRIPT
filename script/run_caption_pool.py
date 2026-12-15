"""Add content, then verify: pool several caption sources and keep the lines the verifier trusts most.

Deletion-only filtering of LaViLa is capped (oracle deletion ~= the 7B verifier ~= 325). Here the pool has
  L  LaViLa (line, second) units (180 per clip; margins from caption-verify-7b, not recomputed)
  A  plan C captions written by the 7B VLM (~89 lines per clip, all 500 questions)
  B  captions written by the 32B VLM (caption-32b r5; Rest-200 only)
A and B lines are verified here with the same verifier, prompt and frames (t-1, t, t+1) as caption-verify-7b.
No question or option is used for verification or selection.

Reader: 7B, text only, letter scoring. Arms (rows in time order, ids prefixed by source, text never rewritten):
  lav_full, lav_ver60           anchors (must reproduce caption-verify-7b: 308, 325)
  a_full                        7B captions only
  pool_la_all                   LaViLa + 7B captions, everything
  pool_la_ver108 / _ver72       top-margin 108 / 72 units of the L+A pool (same counts as lav_ver60 / lav_ver40)
  pool_la_rnd108                108 random units of the L+A pool (seed = question id)
  Rest-200 only: b_full, pool_lab_all, pool_lab_ver108
Pre-registered: pool_la_ver108 vs lav_ver60 (does a second source help under verification) and vs pool_la_rnd108;
Rest-200 >= 4 more correct and exact McNemar p < .05. Rest-only: pool_lab_ver108 vs lav_ver60.

  prepare / supervise --gpu 0123 / report
"""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_narration as narr
from script import run_caption_verify as cv
from script import run_frame_clean as clean
from script import run_frame_sim as rfs
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_pool.py'
VERSION = 'caption-pool-verify-7b-v1'
VER = clean.WORK / 'caption-verify-7b-500-20261129-r1'
C32 = clean.WORK / 'caption-32b-500-20261129-r5'
ARMS_ALL = ('lav_full', 'lav_ver60', 'a_full', 'pool_la_all', 'pool_la_ver108', 'pool_la_ver72', 'pool_la_rnd108')
ARMS_REST = ('b_full', 'pool_lab_all', 'pool_lab_ver108')


def units_of(rows, prefix):
    """-> [(unit id, second, row dict with one interval and a prefixed id)]; one unit per (row, second)."""
    out = []
    for i, r in enumerate(rows):
        for s, e in r['intervals']:
            out.append(dict(key=f'{prefix}{i}@{s}', second=int(s), row=i, src=prefix))
    return out


def build_rows(sources, keep):
    """sources: {prefix: rows}; keep: set of unit keys -> merged rows, chronological, intervals restricted to kept."""
    rows = []
    for prefix, src in sources.items():
        for i, r in enumerate(src):
            iv = [[s, e] for s, e in r['intervals'] if f'{prefix}{i}@{s}' in keep]
            if iv:
                rows.append(dict(r, source_id=f'{prefix}{i}', intervals=iv))
    rows.sort(key=lambda r: (r['intervals'][0][0], r['source_id']))
    return rows


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(VER / 'cohort.json')
    rest = set(read(VER / 'cohorts.json')['rest'])
    out.mkdir(parents=True)
    counts = dict(L=[], A=[], B=[])
    for uid in ids:
        case = out / 'cases' / uid
        case.mkdir(parents=True)
        lav = read(VER / 'cases' / uid / 'rows.json')['rows']
        a = read(C32 / 'cases' / uid / 'arms' / 'c7.json')['rows']
        sources = dict(L=lav, A=a)
        if uid in rest:
            sources['B'] = read(C32 / 'shards' / 's0' / 'runs' / uid / 'captions.json')['rows']
        units = {p: units_of(rows, p) for p, rows in sources.items()}
        for p in units:
            counts[p].append(len(units[p]))
        margins_l = read(VER / 'shards' / 's0' / 'runs' / uid / 'scores.json')['margins']
        if [(u['row'], u['second']) for u in units['L']] != [tuple(x) for x in read(VER / 'cases' / uid / 'rows.json')['units']]:
            raise ValueError('LaViLa unit order differs from caption-verify-7b for ' + uid)
        original = read(VER / 'cases' / uid / 'original_qa.json')
        seconds = sorted({u['second'] for p in ('A', 'B') if p in units for u in units[p]})
        write(case / 'frames.json', rfs.frame_list(uid, sorted({min(179, max(0, t + d)) for t in seconds for d in (-1, 0, 1)})))
        write(case / 'pool.json', dict(sources=sources, units=units, margins_L=margins_l, rest=uid in rest))
        shutil.copyfile(VER / 'cases' / uid / 'original_qa.json', case / 'original_qa.json')
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(VER / name, out / name)
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, model='7b', planned=len(ids),
        arms=list(ARMS_ALL), arms_rest_only=list(ARMS_REST), verifier_prompt=cv.PROMPT,
        mean_units={p: sum(v) / len(v) for p, v in counts.items() if v}, sources=dict(L=str(VER), A=str(C32), B=str(C32)),
        criterion='pool_la_ver108 vs lav_ver60 and vs pool_la_rnd108; Rest-200 >= 4 and exact McNemar p < .05',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'source ids are renamed with a source prefix (L/A/B); row text is never rewritten',
                  'B (32B captions) exists only for Rest-200'],
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), mean_units={p: round(sum(v) / len(v), 1) for p, v in counts.items() if v})


def top(keys, margin, n):
    """Highest margin first; ties -> earlier position in the pool (same rule as caption-verify-7b)."""
    return {keys[i] for i in sorted(range(len(keys)), key=lambda i: (-margin[keys[i]], i))[:n]}


def selections(pool, margin, uid):
    L = [u['key'] for u in pool['units']['L']]
    A = [u['key'] for u in pool['units']['A']]
    la = L + A
    rnd = list(la)
    random.Random(uid).shuffle(rnd)
    out = dict(lav_full=set(L), lav_ver60=top(L, margin, max(1, round(len(L) * 0.6))), a_full=set(A),
               pool_la_all=set(la), pool_la_ver108=top(la, margin, 108), pool_la_ver72=top(la, margin, 72),
               pool_la_rnd108=set(rnd[:108]))
    if 'B' in pool['units']:
        B = [u['key'] for u in pool['units']['B']]
        out.update(b_full=set(B), pool_lab_all=set(la + B), pool_lab_ver108=top(la + B, margin, 108))
    return out


def work(out):
    clean.verify(out)
    narr.configure('7b')
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    reader = r32.Reader32()
    narr.reserve_headroom(reader.torch, r32.LEASE_MIB)
    ver = cv.Verifier(reader)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        pool = read(case / 'pool.json')
        frames = {f['time']: f for f in read(case / 'frames.json')}
        margin = {u['key']: m for u, m in zip(pool['units']['L'], pool['margins_L'])}
        cache = {}
        s = time.monotonic()
        for p in ('A', 'B'):
            for u in pool['units'].get(p, []):
                fr = list({t: frames[t] for t in (min(179, max(0, u['second'] + d)) for d in (-1, 0, 1))}.values())
                imgs = [cache.setdefault(f['time'], reader.images([f])[0]) for f in fr]
                margin[u['key']] = ver.margin(pool['sources'][p][u['row']]['text'], fr, imgs)
        verify_seconds = time.monotonic() - s
        original = read(case / 'original_qa.json')
        sel = selections(pool, margin, uid)
        value = dict(question_id=uid, margins={k: v for k, v in margin.items() if not k.startswith('L')},
                     verify_seconds=verify_seconds, kept={}, source_mix={})
        s = time.monotonic()
        for arm, keep in sel.items():
            rows = build_rows(pool['sources'], keep)
            value[arm] = reader.letters_of(pc.reader_input(original, rows), [], [])
            value['kept'][arm] = len(keep)
            value['source_mix'][arm] = {p: sum(k.startswith(p) for k in keep) for p in pool['sources']}
        if index == 0:
            prior = read(cv_scores(uid))
            pairs = (('lav_full', 'full'), ('lav_ver60', 'ver60'))
            tok = {a: abs(value[a]['tokens'] - prior[b]['tokens']) / prior[b]['tokens'] for a, b in pairs}
            dif = {a: max(abs(x - y) for x, y in zip(value[a]['normalized'], prior[b]['normalized'])) for a, b in pairs}
            ok = all(x < 0.05 for x in tok.values()) and all(x < 1.0 for x in dif.values())
            write(folder / 'gate.json', dict(at=now(), passed=ok, relative_token_diff=tok, max_score_diff=dif,
                                             note='row ids are renamed (source prefix), text identical; small differences expected'))
            if not ok:
                raise RuntimeError('Gate failed: LaViLa anchors differ from caption-verify-7b')
        value.update(scoring_seconds=time.monotonic() - s, complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, verify_seconds=round(verify_seconds, 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def cv_scores(uid):
    return VER / 'shards' / 's0' / 'runs' / uid / 'scores.json'


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results), complete=len(results) == len(ids))
    if results:
        rs = list(results.values())
        value['mean_verify_seconds'] = sum(r['verify_seconds'] for r in rs) / len(rs)
        for arm in ('pool_la_ver108', 'pool_la_ver72', 'pool_lab_ver108'):
            have = [r for r in rs if arm in r['source_mix']]
            if have:
                value.setdefault('mean_source_mix', {})[arm] = {p: sum(r['source_mix'][arm].get(p, 0) for r in have) / len(have)
                                                                for p in ('L', 'A', 'B')}
        ml = {p: [m for r in rs for k, m in r['margins'].items() if k.startswith(p)] for p in ('A', 'B')}
        value['mean_margin'] = {p: sum(v) / len(v) for p, v in ml.items() if v}
        value['margin_positive_fraction'] = {p: sum(m > 0 for m in v) / len(v) for p, v in ml.items() if v}
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS_ALL}
        value['agreement_with_caption_verify_7b'] = {a: sum(pred[a][u] == rc.argmax(read(cv_scores(u))[b]['normalized'])
                                                            for u in ids) for a, b in (('lav_full', 'full'), ('lav_ver60', 'ver60'))}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS_ALL}
        rest = cohorts['rest']
        pr = {a: {u: rc.argmax(results[u][a]['normalized']) for u in rest} for a in ARMS_REST}
        value['correct_rest_only'] = {a: sum(p[u] == int(gold[u]) for u in rest) for a, p in pr.items()}
        value['comparisons'] = []
        for a, b in (('pool_la_ver108', 'lav_ver60'), ('pool_la_ver108', 'pool_la_rnd108'), ('pool_la_ver108', 'pool_la_all'),
                     ('pool_la_all', 'lav_full'), ('a_full', 'lav_full'), ('pool_la_ver72', 'lav_ver60')):
            r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=f'{a} vs {b}', helps_on_rest=helps(r['rest']), **r))
        for a, b in (('pool_lab_ver108', 'lav_ver60'), ('pool_lab_ver108', 'pool_la_ver108'), ('pool_lab_all', 'lav_full')):
            pb = pred[b] if b in pred else pr[b]
            r = dict(rest=paired(pr[a], pb, rest, gold))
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
        narr.configure('7b'); r32.ENTRY = ENTRY
        r32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
