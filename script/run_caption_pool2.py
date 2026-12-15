"""More sources: add the 1 fps 7B captions (QL run) to the verified caption pool.

Pool: L LaViLa, A plan C 7B captions (10 s windows), Q 7B captions written from one frame per second (QL run,
180 lines per clip), and on Rest-200 also B (32B captions). Margins of L / A / B are reused from
caption-verify-7b and caption-pool-7b r1; only Q lines are verified here (same verifier, prompt, frames).
No question or option is used for verification or selection.

Reader: 7B, text only. Arms:
  pool_la_ver108                 anchor (must reproduce caption-pool-7b r1)
  q_full
  pool_laq_all, pool_laq_ver108, pool_laq_ver180, pool_laq_rnd108
  Rest-200 only: pool_lab_ver108 (anchor), pool_labq_ver108, pool_labq_ver180
Pre-registered: pool_laq_ver108 vs pool_la_ver108 (all 500 available; criterion on Rest-200 >= 4 and p < .05);
Rest only: pool_labq_ver108 vs pool_lab_ver108. pool_laq_ver180 vs pool_laq_ver108 reported (budget).
  prepare / supervise --gpu 0123 / report
"""
import argparse, json, os, random, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_narration as narr
from script import run_caption_verify as cv
from script import run_caption_pool as cp
from script import run_frame_clean as clean
from script import run_frame_sim as rfs
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_pool2.py'
VERSION = 'caption-pool-verify-7b-v2-four-sources'
POOL1 = clean.WORK / 'caption-pool-7b-500-20261130-r1'
QL = clean.WORK / 'QL-qwen-lavila-1s1f-500-20261125-r1'
ARMS_ALL = ('pool_la_ver108', 'q_full', 'pool_laq_all', 'pool_laq_ver108', 'pool_laq_ver180', 'pool_laq_rnd108')
ARMS_REST = ('pool_lab_ver108', 'pool_labq_ver108', 'pool_labq_ver180')


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(POOL1 / 'report.json').get('complete'):
        raise ValueError('caption-pool r1 not complete')
    ids = read(POOL1 / 'cohort.json')
    out.mkdir(parents=True)
    nq = []
    for uid in ids:
        case = out / 'cases' / uid
        case.mkdir(parents=True)
        pool = read(POOL1 / 'cases' / uid / 'pool.json')
        qrows = read(next(iter(QL.glob(f'shards/s*/runs/{uid}/qfull_input.json'))))['rows']
        if any(len(r['intervals']) != 1 for r in qrows):
            raise ValueError('Expected one interval per Q row')
        pool['sources']['Q'] = qrows
        pool['units']['Q'] = cp.units_of(qrows, 'Q')
        prior = read(POOL1 / 'shards' / 's0' / 'runs' / uid / 'scores.json')['margins']
        margins = {u['key']: m for u, m in zip(pool['units']['L'], pool['margins_L'])}
        margins.update(prior)
        missing = [u['key'] for p in ('A', 'B') for u in pool['units'].get(p, []) if u['key'] not in margins]
        if missing:
            raise ValueError('Missing reused margins for ' + uid)
        pool['margins_reused'] = margins
        nq.append(len(qrows))
        seconds = sorted({u['second'] for u in pool['units']['Q']})
        write(case / 'frames.json', rfs.frame_list(uid, sorted({min(179, max(0, t + d)) for t in seconds for d in (-1, 0, 1)})))
        write(case / 'pool.json', pool)
        shutil.copyfile(POOL1 / 'cases' / uid / 'original_qa.json', case / 'original_qa.json')
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(POOL1 / name, out / name)
    write(out / 'experiment.json', dict(version=VERSION, created_at=now(), entry=ENTRY, model='7b', planned=len(ids),
          arms=list(ARMS_ALL), arms_rest_only=list(ARMS_REST), mean_q_rows=sum(nq) / len(nq),
          sources=dict(L_A_B=str(POOL1), Q=str(QL)), verifier_prompt=cv.PROMPT,
          criterion='pool_laq_ver108 vs pool_la_ver108; Rest: pool_labq_ver108 vs pool_lab_ver108; Rest-200 >= 4 and p < .05',
          cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                    'A and Q are both written by the 7B VLM (different sampling: 5 frames / 10 s vs 1 frame / s)'],
          failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), mean_q_rows=sum(nq) / len(nq))


def selections(pool, margin, uid):
    keys = {p: [u['key'] for u in pool['units'][p]] for p in pool['units']}
    la, laq = keys['L'] + keys['A'], keys['L'] + keys['A'] + keys['Q']
    rnd = list(laq)
    random.Random(uid).shuffle(rnd)
    out = dict(pool_la_ver108=cp.top(la, margin, 108), q_full=set(keys['Q']), pool_laq_all=set(laq),
               pool_laq_ver108=cp.top(laq, margin, 108), pool_laq_ver180=cp.top(laq, margin, 180),
               pool_laq_rnd108=set(rnd[:108]))
    if 'B' in keys:
        lab = la + keys['B']
        labq = lab + keys['Q']
        out.update(pool_lab_ver108=cp.top(lab, margin, 108), pool_labq_ver108=cp.top(labq, margin, 108),
                   pool_labq_ver180=cp.top(labq, margin, 180))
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
        margin = dict(pool['margins_reused'])
        cache, new = {}, {}
        s = time.monotonic()
        for u in pool['units']['Q']:
            fr = list({t: frames[t] for t in (min(179, max(0, u['second'] + d)) for d in (-1, 0, 1))}.values())
            imgs = [cache.setdefault(f['time'], reader.images([f])[0]) for f in fr]
            new[u['key']] = ver.margin(pool['sources']['Q'][u['row']]['text'], fr, imgs)
        margin.update(new)
        verify_seconds = time.monotonic() - s
        original = read(case / 'original_qa.json')
        value = dict(question_id=uid, margins_Q=new, verify_seconds=verify_seconds, source_mix={})
        for arm, keep in selections(pool, margin, uid).items():
            value[arm] = reader.letters_of(pc.reader_input(original, cp.build_rows(pool['sources'], keep)), [], [])
            value['source_mix'][arm] = {p: sum(k.startswith(p) for k in keep) for p in pool['sources']}
        if index == 0:
            prior = read(POOL1 / 'shards' / 's0' / 'runs' / uid / 'scores.json')['pool_la_ver108']
            d = max(abs(x - y) for x, y in zip(value['pool_la_ver108']['raw'], prior['raw']))
            write(folder / 'gate.json', dict(at=now(), passed=d < 0.1, anchor_diff_vs_pool_r1=d))
            if d >= 0.1:
                raise RuntimeError('Gate failed: anchor differs from caption-pool r1')
        value.update(complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, verify_seconds=round(verify_seconds, 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results), complete=len(results) == len(ids))
    if results:
        rs = list(results.values())
        mq = [m for r in rs for m in r['margins_Q'].values()]
        value['q_margin_positive_fraction'] = sum(m > 0 for m in mq) / len(mq)
        for arm in ('pool_laq_ver108', 'pool_laq_ver180', 'pool_labq_ver108'):
            have = [r for r in rs if arm in r['source_mix']]
            if have:
                value.setdefault('mean_source_mix', {})[arm] = {p: sum(r['source_mix'][arm].get(p, 0) for r in have) / len(have)
                                                                for p in ('L', 'A', 'B', 'Q')}
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS_ALL}
        value['anchor_agreement_with_pool_r1'] = sum(pred['pool_la_ver108'][u] == rc.argmax(
            read(POOL1 / 'shards' / 's0' / 'runs' / u / 'scores.json')['pool_la_ver108']['normalized']) for u in ids)
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS_ALL}
        rest = cohorts['rest']
        pr = {a: {u: rc.argmax(results[u][a]['normalized']) for u in rest} for a in ARMS_REST}
        value['correct_rest_only'] = {a: sum(p[u] == int(gold[u]) for u in rest) for a, p in pr.items()}
        value['comparisons'] = []
        for a, b in (('pool_laq_ver108', 'pool_la_ver108'), ('pool_laq_ver180', 'pool_laq_ver108'),
                     ('pool_laq_ver108', 'pool_laq_rnd108'), ('pool_laq_ver108', 'pool_laq_all'), ('q_full', 'pool_la_ver108')):
            r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=f'{a} vs {b}', helps_on_rest=helps(r['rest']), **r))
        for a, b in (('pool_labq_ver108', 'pool_lab_ver108'), ('pool_labq_ver180', 'pool_lab_ver108')):
            r = dict(rest=paired(pr[a], pr[b], rest, gold))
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
