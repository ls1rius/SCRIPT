"""Label probe for the trained scoring head (follow-up of script/run_score_head.py).

Why: the head trained on leave-one-block-out drops of the pseudo answer did not learn (validation Spearman ~0);
those labels track one option while the head never sees options, and single-block removal barely moves the
reader. This probe measures, with the same frozen reader and no training:

  pilot  (200 train + 100 val questions of the score-head run, same rows/blocks)
         per 10 s block: keep-only letter distribution, remove-one distribution, plus question-only and full.
  eval   (the 500 evaluation questions, parent ranked_rq rows/budgets)
         the same distributions, the narration pseudo answer, and three ORACLE selections read by the reader:
           oracle_drop        rank blocks by pseudo-answer log-prob drop when removed (the trained label)
           oracle_kl_keep     rank blocks by KL(keep-only || question-only)   (option-agnostic magnitude)
           oracle_kl_remove   rank blocks by KL(full || remove-one)           (option-agnostic magnitude)
         Each uses the parent's 60% budget, ranking tie rule and chronological reading order.

Oracle arms see the evaluation questions' options (and oracle_drop also the official narration through the
pseudo answer): they are UPPER BOUNDS of what a perfect head could do, not deployable methods.

  prepare --out DIR            CPU
  supervise --out DIR --shard i --shards n --gpu 0123
  report --out DIR             CPU (gold labels read only here)
"""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_reader_calibration as calib
from script import run_score_head as srh
from script_core import frame_probe as fp
from script_core import observation_scores as score
from script_core import reader_calibration as rc
from script_core import score_head as sh
from script_core.q4_reader_replay import atomic_write as write, reader_input

read, sha, now = base.read, base.sha, base.now
VERSION = 'R-score-head-label-probe-v1'
ENTRY = 'script/run_label_probe.py'
HEAD_RUN = srh.WORK / 'R-score-head-20261125-r1'
PILOT_TRAIN, PILOT_VAL = 200, 100
ORACLES = ('oracle_drop', 'oracle_kl_keep', 'oracle_kl_remove')


def block_first(row):
    """Evaluation rows may be merged across blocks (4%); they belong to the block of their first second."""
    return min(a for a, _ in row['intervals']) // sh.BLOCK_SECONDS


def kl(p, q):
    """KL(p || q) for normalized log-prob lists."""
    return sum(math.exp(a) * (a - b) for a, b in zip(p, q))


def labels(dist):
    out = {}
    if 'pseudo' in dist:
        k = dist['pseudo']
        out['drop'] = {b: dist['full'][k] - v[k] for b, v in dist['remove'].items()}
    out['kl_keep'] = {b: kl(v, dist['question_only']) for b, v in dist['keep'].items()}
    out['kl_remove'] = {b: kl(dist['full'], v) for b, v in dist['remove'].items()}
    return out


# ---------------------------------------------------------------- prepare

def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    srh.verify(HEAD_RUN)
    splits, order = read(HEAD_RUN / 'splits.json'), read(HEAD_RUN / 'cohort.json')
    train, val = set(splits['train']), set(splits['val'])
    pilot_train = [u for u in order if u in train][:PILOT_TRAIN]
    pilot_val = [u for u in order if u in val][:PILOT_VAL]
    published = srh.parent_results()
    test = splits['test']
    out.mkdir(parents=True)
    for uid in pilot_train + pilot_val:
        shutil.copytree(HEAD_RUN / 'cases' / uid, out / 'cases' / uid)
    for uid in test:
        parent = published[uid] / 'cases' / uid
        narration = read(srh.NARR_REPLAY / 'cases' / uid / 'arms' / 'human_both.json')['final_input']
        write(out / 'cases' / uid / 'case.json', dict(
            question_id=uid, split='test', parent=str(published[uid]), original=read(parent / 'original_qa.json'),
            rows=read(parent / 'pool_input.json')['rows'], narration_final=narration))
    pilot = [('pilot', u) for u in pilot_train + pilot_val]
    items = pilot + [('test', u) for u in test]
    write(out / 'cohort.json', [u for _, u in items])
    write(out / 'items.json', items)
    write(out / 'splits.json', dict(pilot_train=pilot_train, pilot_val=pilot_val, test=test))
    write(out / 'qa_config.json', read(HEAD_RUN / 'qa_config.json'))
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, head_run=str(HEAD_RUN),
        pilot=dict(train=len(pilot_train), val=len(pilot_val), rows='score-head case rows (LaViLa full set)',
                   selection='first questions of the score-head cohort order per split'),
        evaluation=dict(questions=len(test), rows='parent ranked_rq pool rows; block = first second // 10',
                        oracles=list(ORACLES), budget='parent 60% budget, unchanged rank/fit_budget path'),
        reader='same letter scorer (prediction: prefix, A-E log-probs renormalized)',
        cautions=['oracle arms are upper bounds: they use evaluation options (oracle_drop also narration)',
                  'the 500 evaluation questions were analysed before',
                  'pilot is a subset; probe results decide whether a full relabel is worth running'],
        resource=dict(admission_mib=base.ADMISSION_MIB, physical_pool_mib=base.POOL_MIB),
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(items)))
    return dict(pilot_train=len(pilot_train), pilot_val=len(pilot_val), test=len(test))


def verify(out):
    for rel, expected in read(out / 'frozen_hashes.json').items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen file changed: ' + rel)


# ---------------------------------------------------------------- GPU worker

def distributions(scorer, original, rows, block_fn):
    blocks = sorted({block_fn(r) for r in rows})
    d = dict(question_only=scorer.letters_of(reader_input(original, []))['normalized'],
             full=scorer.letters_of(reader_input(original, rows))['normalized'], keep={}, remove={})
    for b in blocks:
        d['keep'][b] = scorer.letters_of(reader_input(original, [r for r in rows if block_fn(r) == b]))['normalized']
        d['remove'][b] = scorer.letters_of(reader_input(original, [r for r in rows if block_fn(r) != b]))['normalized']
    return d


def work(out, shard, shards):
    verify(out)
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
    first = read(out / 'cohort.json')[0]
    shutil.copytree(out / 'cases' / first, gate / 'cases' / first)
    write(gate / 'cohort.json', [first])
    base.functional_gate(gate, backend, sync)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(gate, scorer)
    _, processor = backend.load('vlm')

    def count_tokens(final):
        messages = [dict(role='system', content=final['head']), dict(role='user', content=final['prompts'][0])]
        return len(processor.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    items = read(out / 'items.json')[shard::shards]
    checked = 0
    for index, (kind, uid) in enumerate(items):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, kind=kind, completed=index,
              planned=len(items), stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
        t0 = time.monotonic()
        case = read(out / 'cases' / uid / 'case.json')
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        if kind == 'pilot':
            d = distributions(scorer, case['original'], case['rows'], sh.block_of)
            prior = read(next(HEAD_RUN.glob(f'shards/s*/runs/{uid}/result.json')))
            check = dict(full_argmax_matches_head_run=fp.argmax(d['full']) == fp.argmax(prior['full']['normalized']),
                         full_max_abs_diff=max(abs(a - b) for a, b in zip(d['full'], prior['full']['normalized'])))
            write(dest / 'result.json', dict(question_id=uid, kind=kind, distributions=d, labels=labels(d),
                                             check=check, seconds=time.monotonic() - t0, complete=True, at=now()))
            print(json.dumps(dict(shard=shard, completed=index + 1, kind=kind, seconds=round(time.monotonic() - t0, 1))),
                  flush=True)
            continue
        original, rows = case['original'], case['rows']
        parent = Path(case['parent'])
        prior = read(parent / 'runs' / uid / 'result.json')
        d = distributions(scorer, original, rows, block_first)
        d['pseudo'] = fp.argmax(scorer.letters_of(case['narration_final'])['normalized'])
        lab = labels(d)
        arms, selected, check = {}, {}, {}
        if checked < 10:      # unchanged ranking/budget path and reader reproduce the parent's ranked_rq
            again = score.fit_budget(original, rows, score.rank(rows, prior['levels']['rq']), prior['budget'],
                                     count_tokens)
            if [r['source_id'] for r in again[0]] != prior['selected']['ranked_rq']:
                raise RuntimeError('Ranking/budget path does not reproduce ranked_rq for ' + uid)
            letters = scorer.letters_of(again[1])['normalized']
            check = dict(ranked_rq_selection_reproduced=True,
                         ranked_rq_argmax_reproduced=fp.argmax(letters) == fp.argmax(prior['ranked_rq']['normalized']),
                         ranked_rq_max_abs_diff=max(abs(a - b) for a, b in zip(letters, prior['ranked_rq']['normalized'])))
            checked += 1
        for arm, name in zip(ORACLES, ('drop', 'kl_keep', 'kl_remove')):
            values = {r['source_id']: lab[name][block_first(r)] for r in rows}
            chosen = score.fit_budget(original, rows, score.rank(rows, values), prior['budget'], count_tokens)
            arms[arm] = scorer.letters_of(chosen[1])
            selected[arm] = dict(ids=[r['source_id'] for r in chosen[0]], tokens=chosen[2])
        sync()
        write(dest / 'result.json', dict(question_id=uid, kind=kind, distributions=d, labels=lab, arms=arms,
                                         selected=selected, budget=prior['budget'], check=check,
                                         seconds=time.monotonic() - t0, complete=True, at=now()))
        print(json.dumps(dict(shard=shard, completed=index + 1, kind=kind, seconds=round(time.monotonic() - t0, 1))),
              flush=True)
    bad = [c for c in (read(r) for r in folder.glob('runs/*/result.json'))
           if c['kind'] == 'test' and c['check'] and not c['check']['ranked_rq_argmax_reproduced']]
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(items), planned=len(items),
                                         reader_argmax_mismatches_in_checks=len(bad), pid=os.getpid()))


def supervise(out, shard, shards, gpus):
    from script.gpu_queue import acquire
    verify(out)
    control = out / 'control' / f's{shard}'
    if control.exists():
        raise ValueError('Already launched; do not restart')
    control.mkdir(parents=True)
    policy = dict(preference=list(gpus), minimum_free_mib=base.ADMISSION_MIB, stable_observations=3)
    write(control / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, resource_policy=policy))
    update = lambda state, **v: write(control / 'queue_status.json', dict(at=now(), state=state, controller_pid=os.getpid(), **v))
    progress_path = out / 'shards' / f's{shard}' / 'progress.json'
    try:
        update('waiting_for_gpu')
        with acquire(policy, lambda x: update('waiting_for_gpu', **x)) as (lease, _):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease['uuid'], VIDEOAGENT_GPU_LEASE=lease['reservation_id'],
                       VIDEOAGENT_PHYSICAL_CUDA_POOL='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
            with (control / 'worker.log').open('x') as log:
                child = subprocess.Popen([sys.executable, str(ROOT / ENTRY), 'work', '--out', str(out), '--shard',
                                          str(shard), '--shards', str(shards)], cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT)
                while child.poll() is None:
                    progress = read(progress_path) if progress_path.exists() else None
                    update('running', gpu=lease, worker_pid=child.pid, progress=progress)
                    if progress and progress.get('state') == 'running':
                        if time.time() - progress['stage_started_unix'] > progress['hard_allowance_seconds']:
                            child.kill()
                            raise RuntimeError('Question exceeded its hard allowance')
                    time.sleep(10)
                if child.returncode:
                    raise RuntimeError(f'Worker exited {child.returncode}; see worker.log')
        update('complete')
    except BaseException as e:
        write(control / 'failure.json', dict(at=now(), error=repr(e)))
        update('failed', error=repr(e))
        raise


# ---------------------------------------------------------------- report

def _collect(out):
    found = {}
    for f in out.glob('shards/s*/runs/*/result.json'):
        r = read(f)
        if r['question_id'] in found:
            raise ValueError('Question done twice')
        found[r['question_id']] = r
    return found


def _overlap_rho(case, blocks, y, words_of):
    import re
    from scipy.stats import spearmanr
    stop = set('a an the of to and in on with his her he she c is are at by for from as it its this that into while '
               'their they which or be then what how does did video throughout overall primary'.split())
    W = lambda s: {w for w in re.findall(r'[a-z]+', s.lower()) if w not in stop and len(w) > 2}
    text = {b: '' for b in blocks}
    for r in case['rows']:
        if sh.block_of(r) in text:
            text[sh.block_of(r)] += ' ' + r['text']
    ref = W(words_of)
    x = [len(W(text[b]) & ref) for b in blocks]
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rho = spearmanr(x, y).correlation
    return None if rho != rho else rho


def _probe(out, splits, results, label):
    """Closed-form ridge on block-mean frozen features (from the score-head run) -> per-question standardized
    label. Ridge strength chosen by 5-fold CV on pilot-train only; Spearman reported on pilot-val."""
    import torch
    head_runs = srh.collect(HEAD_RUN)

    def load(uid):
        r = results[uid]
        y = r['labels'][label] if label != 'old_drop' else None
        prior = read(head_runs[uid] / 'result.json')
        if y is None:
            y = prior['drops']
        f = torch.load(head_runs[uid] / 'features.pt')
        blocks = sorted(int(b) for b in y)
        rb = prior['row_blocks']
        X = torch.stack([f['features'][[i for i, s in enumerate(f['ids']) if rb[s] == b]].float().mean(0) for b in blocks])
        t = torch.tensor([float(y[str(b)] if str(b) in y else y[b]) for b in blocks])
        t = (t - t.mean()) / (t.std() + 1e-6)
        return X, t

    tr = [load(u) for u in splits['pilot_train'] if u in results]
    va = [load(u) for u in splits['pilot_val'] if u in results]
    mu = torch.cat([x for x, _ in tr]).mean(0)
    sd = torch.cat([x for x, _ in tr]).std(0) + 1e-4

    def fit(items, lam):
        X = torch.cat([(x - mu) / sd for x, _ in items]).double()
        y = torch.cat([t for _, t in items]).double()
        return torch.linalg.solve(X.T @ X + lam * torch.eye(X.shape[1], dtype=X.dtype), X.T @ y)

    def rho(items, w):
        vals = [sh.spearman(((x - mu) / sd).double().matmul(w).tolist(), t.tolist()) for x, t in items]
        return sum(vals) / len(vals)

    lams = [1e2, 1e3, 1e4, 1e5, 1e6]
    cv = {}
    for lam in lams:
        scores = []
        for k in range(5):
            held = tr[k::5]
            rest = [x for i, x in enumerate(tr) if i % 5 != k]
            scores.append(rho(held, fit(rest, lam)))
        cv[lam] = sum(scores) / 5
    best = max(cv, key=cv.get)
    w = fit(tr, best)
    return dict(cv_spearman={str(k): v for k, v in cv.items()}, chosen_lambda=best, val_spearman=rho(va, w),
                train_spearman=rho(tr, w), questions=dict(train=len(tr), val=len(va)))


def report(out):
    splits, results = read(out / 'splits.json'), _collect(out)
    value = dict(updated_at=now(), version=VERSION)
    head_runs = srh.collect(HEAD_RUN)
    # ---- pilot: label statistics, word-overlap baselines, linear probe on frozen features
    pilot = [u for u in splits['pilot_train'] + splits['pilot_val'] if u in results]
    value['pilot_completed'] = len(pilot)
    if pilot:
        stats = {}
        for name in ('kl_keep', 'kl_remove', 'old_drop'):
            q_rho, opt_rho, mags = [], [], []
            for u in pilot:
                case = read(out / 'cases' / u / 'case.json')
                prior = read(head_runs[u] / 'result.json')
                y = ({int(k): v for k, v in prior['drops'].items()} if name == 'old_drop'
                     else {int(k): v for k, v in results[u]['labels'][name].items()})
                blocks = sorted(y)
                ys = [y[b] for b in blocks]
                mags.append(max(map(abs, ys)))
                for store, words in ((q_rho, case['question']), (opt_rho, case['options'][prior['pseudo_answer']])):
                    r = _overlap_rho(case, blocks, ys, words)
                    if r is not None:
                        store.append(r)
            mags.sort()
            stats[name] = dict(question_word_overlap_rho=sum(q_rho) / len(q_rho),
                               pseudo_option_word_overlap_rho=sum(opt_rho) / len(opt_rho),
                               max_abs_label_median=mags[len(mags) // 2])
            if len(splits['pilot_val']) and all(u in results for u in splits['pilot_val'][:10]):
                stats[name]['ridge_probe'] = _probe(out, splits, results, name)
        value['pilot'] = stats
        value['pilot_full_argmax_matches_head_run'] = sum(results[u]['check']['full_argmax_matches_head_run']
                                                          for u in pilot)
    # ---- evaluation: oracle upper bounds
    test = [u for u in splits['test'] if u in results]
    value['test_completed'] = len(test)
    if test:
        gold = read(srh.FRAME_PROBE / 'evaluation_only.json')
        cohorts = read(srh.FRAME_PROBE / 'cohorts.json')
        published = srh.parent_results()
        pred = {a: {} for a in ('full', 'uniform', 'ranked_rq') + ORACLES}
        for u in test:
            prior = read(published[u] / 'runs' / u / 'result.json')
            for a in pred:
                pred[a][u] = fp.argmax((results[u]['arms'] if a in ORACLES else prior)[a]['normalized'])
        groups = dict(all=test, dev=[u for u in cohorts['dev'] if u in test], rest=[u for u in cohorts['rest'] if u in test])
        value['correct'] = {a: {g: sum(p[u] == int(gold[u]) for u in us) for g, us in groups.items()}
                            for a, p in pred.items()}
        value['paired'] = {f'{o}__vs__{b}': fp.compare(pred[o], pred[b], test, gold)
                           for o in ORACLES for b in ('uniform', 'ranked_rq', 'full')}
        value['pseudo_matches_gold'] = sum(results[u]['distributions']['pseudo'] == int(gold[u]) for u in test)
        checks = [results[u]['check'] for u in test if results[u]['check']]
        value['reproduction'] = dict(checked=len(checks),
                                     ranked_rq_argmax_reproduced=sum(c['ranked_rq_argmax_reproduced'] for c in checks),
                                     max_abs_diff=max([c['ranked_rq_max_abs_diff'] for c in checks], default=None))
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'report'):
        sub.add_parser(name).add_argument('--out', type=Path, required=True)
    w = sub.add_parser('work')
    w.add_argument('--out', type=Path, required=True)
    w.add_argument('--shard', type=int, required=True); w.add_argument('--shards', type=int, required=True)
    s = sub.add_parser('supervise')
    s.add_argument('--out', type=Path, required=True)
    s.add_argument('--shard', type=int, default=0); s.add_argument('--shards', type=int, default=1)
    s.add_argument('--gpu', required=True)
    a = ap.parse_args()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(a.out), indent=1))
    elif a.cmd == 'work':
        work(a.out, a.shard, a.shards)
    elif a.cmd == 'supervise':
        supervise(a.out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(a.out), indent=1))


if __name__ == '__main__':
    main()
