"""Fix the verifier's bias towards true-but-empty lines: per-source quotas and an informativeness term.

No new verification: margins of L / A / B / Q units come from caption-pool2-7b (which reused the earlier ones).
Informativeness of a unit = mean idf of its content words inside the clip's pool (idf_w = log(N / n_w), N = units
in that pool, n_w = units containing w; stop words removed, stemmed; 0 without content words). No question used.
Combined rank = within-pool rank of margin + within-pool rank of informativeness (ties -> higher margin).

Reader: 7B, text only. Arms (108 units each unless noted):
  pool_la_ver108                 anchor (340 in caption-pool r1 / pool2)
  pool_la_info108                L+A pool, combined rank
  pool_la_infoonly108            L+A pool, informativeness only (control: is it just rarity?)
  pool_laq_quota108              36 highest-margin units from each of L, A, Q
  pool_laq_info108               L+A+Q pool, combined rank
  Rest-200 only: pool_lab_ver108 (anchor 142), pool_lab_info108, pool_labq_quota108 (27 per source)
Pre-registered: pool_la_info108 vs pool_la_ver108; pool_laq_quota108 vs pool_la_ver108; Rest: pool_lab_info108 vs
pool_lab_ver108. Rest-200 >= 4 more correct and exact McNemar p < .05.
  prepare / supervise --gpu 0123 / report
"""
import argparse, json, math, os, shutil, sys, time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_narration as narr
from script import run_caption_pool as cp
from script import run_caption_verify_oracle as orc
from script import run_caption_verify_comb as comb
from script import run_frame_clean as clean
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_pool3.py'
VERSION = 'caption-pool-quota-informativeness-7b-v1'
POOL2 = clean.WORK / 'caption-pool2-7b-500-20261130-r1'
ARMS_ALL = ('pool_la_ver108', 'pool_la_info108', 'pool_la_infoonly108', 'pool_laq_quota108', 'pool_laq_info108')
ARMS_REST = ('pool_lab_ver108', 'pool_lab_info108', 'pool_labq_quota108')
N = 108


def info_scores(keys, text):
    words = {k: orc.words(text[k]) for k in keys}
    df = Counter(w for ws in words.values() for w in ws)
    n = len(keys)
    return {k: (sum(math.log(n / df[w]) for w in ws) / len(ws) if ws else 0.0) for k, ws in words.items()}


def by_combined(keys, margin, text, n, info_only=False):
    info = info_scores(keys, text)
    rm = comb.ranks([margin[k] for k in keys])
    ri = comb.ranks([info[k] for k in keys])
    score = [-(0 if info_only else rm[i]) - ri[i] for i in range(len(keys))]
    order = sorted(range(len(keys)), key=lambda i: (-score[i], -margin[keys[i]], i))
    return {keys[i] for i in order[:n]}


def quota(groups, margin, n):
    per = n // len(groups)
    out = set()
    for keys in groups:
        out |= cp.top(keys, margin, per)
    return out


def selections(pool, margin):
    keys = {p: [u['key'] for u in pool['units'][p]] for p in pool['units']}
    text = {u['key']: pool['sources'][p][u['row']]['text'] for p in pool['units'] for u in pool['units'][p]}
    la = keys['L'] + keys['A']
    laq = la + keys['Q']
    out = dict(pool_la_ver108=cp.top(la, margin, N), pool_la_info108=by_combined(la, margin, text, N),
               pool_la_infoonly108=by_combined(la, margin, text, N, info_only=True),
               pool_laq_quota108=quota([keys['L'], keys['A'], keys['Q']], margin, N),
               pool_laq_info108=by_combined(laq, margin, text, N))
    if 'B' in keys:
        lab = la + keys['B']
        out.update(pool_lab_ver108=cp.top(lab, margin, N), pool_lab_info108=by_combined(lab, margin, text, N),
                   pool_labq_quota108=quota([keys['L'], keys['A'], keys['B'], keys['Q']], margin, N))
    return out


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(POOL2 / 'report.json').get('complete'):
        raise ValueError('caption-pool2 not complete')
    ids = read(POOL2 / 'cohort.json')
    out.mkdir(parents=True)
    mix = {a: Counter() for a in ARMS_ALL + ARMS_REST}
    cnt = Counter()
    for uid in ids:
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        pool = read(POOL2 / 'cases' / uid / 'pool.json')
        sc = read(POOL2 / 'shards' / 's0' / 'runs' / uid / 'scores.json')
        margin = dict(pool['margins_reused'])
        margin.update(sc['margins_Q'])
        original = read(POOL2 / 'cases' / uid / 'original_qa.json')
        for arm, keep in selections(pool, margin).items():
            final = pc.reader_input(original, cp.build_rows(pool['sources'], keep))
            write(case / 'arms' / f'{arm}.json', dict(final_input=final, units=len(keep)))
            cnt[arm] += 1
            for k in keep:
                mix[arm][k[0]] += 1
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(POOL2 / name, out / name)
    mean_mix = {a: {p: round(v / cnt[a], 1) for p, v in sorted(c.items())} for a, c in mix.items()}
    write(out / 'experiment.json', dict(version=VERSION, created_at=now(), entry=ENTRY, model='7b', planned=len(ids),
          arms=list(ARMS_ALL), arms_rest_only=list(ARMS_REST), mean_source_mix=mean_mix, margins_from=str(POOL2),
          criterion='pool_la_info108 / pool_laq_quota108 vs pool_la_ver108; Rest: pool_lab_info108 vs pool_lab_ver108; '
                    'Rest-200 >= 4 and exact McNemar p < .05',
          cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                    'reader noise: renaming row ids alone changed 19 of 500 answers; differences of a few questions are noise'],
          failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), mean_source_mix=mean_mix)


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
        for f in sorted((out / 'cases' / uid / 'arms').glob('*.json')):
            value[f.stem] = reader.letters_of(read(f)['final_input'], [], [])
        if index == 0:
            prior = read(POOL2 / 'shards' / 's0' / 'runs' / uid / 'scores.json')['pool_la_ver108']
            d = max(abs(x - y) for x, y in zip(value['pool_la_ver108']['raw'], prior['raw']))
            write(folder / 'gate.json', dict(at=now(), passed=d < 0.1, anchor_diff_vs_pool2=d))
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
        rest = cohorts['rest']
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS_ALL}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS_ALL}
        pr = {a: {u: rc.argmax(results[u][a]['normalized']) for u in rest} for a in ARMS_REST}
        value['correct_rest_only'] = {a: sum(p[u] == int(gold[u]) for u in rest) for a, p in pr.items()}
        value['comparisons'] = []
        for a in ARMS_ALL[1:]:
            r = {g: paired(pred[a], pred['pool_la_ver108'], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=f'{a} vs pool_la_ver108', helps_on_rest=helps(r['rest']), **r))
        for a in ARMS_REST[1:]:
            r = dict(rest=paired(pr[a], pr['pool_lab_ver108'], rest, gold))
            value['comparisons'].append(dict(name=f'{a} vs pool_lab_ver108 (Rest only)', helps_on_rest=helps(r['rest']), **r))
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
