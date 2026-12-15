"""0..9 unit-level scores on the default scheme's reader rows (U literal spans, graded).

Rows: the default scheme (Q4 adaptive) kept_time reader rows from the reader replay
(LaViLa captions, 500 questions). Each row is split by rule into literal units
(script_core/u_units). The model scores every unit 0..9 (script_core/u_unit_scores v2:
same level definitions as scheme R, question only, no options, same windows as the
Q4 filter), one forward pass per unit: argmax of the ten digit log-probabilities, no
generated text, so no unit can copy an earlier unit's digit. The strict reader of the replay answers once per distinct input:

  unit_all     every unit, rendered through the unit path (rendering control vs archived kept_time)
  score_t      units scored >= t (t = 1..9) plus subject/action/object of any kept sentence
  random_t     the same number of dropped sentences and dropped modifiers as score_t, at random

Identical reader inputs inside one question are answered once and reused (recorded).
The threshold is chosen on Dev-300 (original300) only; Rest-200 (additional200) reports it.
Primary: Rest-200 score_t* vs random_t*, >= 4 more correct and exact McNemar p < .05.

  prepare / verify / supervise / work / report; `--shard k/n` for disjoint GPU shards.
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
from script import run_q4_reader_replay as base
from script_core import q4_reader_replay as replay_core
from script_core import u_units as u
from script_core import u_unit_scores as us
from script_core.config import digest
from script_core.q4_reader_replay import atomic_write as write, exact_mcnemar

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_u_score_replay.py'
PARENT = ROOT / 'workdirs/Q4-reader-replay-500-20261112-r1'
ARMS = ('unit_all', *(f'score_{t}' for t in us.THRESHOLDS), *(f'random_{t}' for t in us.THRESHOLDS))
PRIMARY = 'Rest-200 score_t* vs random_t* (t* chosen on Dev-300), >= 4 more correct and exact McNemar p < .05'


def prepare(out, parent, arm, shard, allocator_mib):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(parent / 'report.json').get('complete'):
        raise ValueError('Parent replay is not complete')
    base.verify(parent)
    k, n = (int(x) for x in shard.split('/'))
    ids = read(parent / 'cohort.json')[k::n]
    out.mkdir(parents=True)
    gold, meta, units_total, windows_total = read(parent / 'evaluation_only.json'), read(parent / 'rows_meta.json'), 0, 0
    for uid in ids:
        source = parent / 'cases' / uid
        binding = read(source / 'binding.json')
        original = Path(binding.get('q4_case') or binding['parent_case']) / 'original_qa.json'
        rows = read(source / 'arms' / (arm + '.json'))['rows']
        requests = us.requests(read(source / 'question.json')['question'], rows)
        for request in requests:
            us.schema(request)
        if sorted(o['source_id'] for r in requests for o in r['observations']) != sorted(r['source_id'] for r in rows):
            raise ValueError('Windows do not cover the rows once: ' + uid)
        if any([x['text'] for x in o['units']] != [x['text'] for x in u.units(row)]
               for r in requests for o in r['observations'] for row in rows if row['source_id'] == o['source_id']):
            raise ValueError('Window units differ from the row split: ' + uid)
        case = out / 'cases' / uid
        write(case / 'rows.json', rows)
        shutil.copyfile(source / 'question.json', case / 'question.json')
        shutil.copyfile(original, case / 'original_qa.json')
        (case / 'arms').mkdir()   # the reader functional gate borrows the generic instruction head from here
        shutil.copyfile(source / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
        write(case / 'binding.json', dict(parent_replay=str(parent), arm=arm,
              parent_files={str(p): sha(p) for p in (source / 'arms' / (arm + '.json'), source / 'question.json', original)}))
        units_total += sum(len(o['units']) for r in requests for o in r['observations'])
        windows_total += len(requests)
    if not read(out / 'cases' / ids[0] / 'arms' / 'question_only.json')['final_input']['head']:   # same lookup as base.functional_gate
        raise ValueError('Reader gate head is missing')
    cfg = read(parent / 'qa_config.json')
    cfg['models'].update(cuda_allocator_limit_mib=allocator_mib, cuda_physical_pool_mib=allocator_mib)   # resource bound only
    write(out / 'qa_config.json', cfg)
    write(out / 'cohort.json', ids)
    cohorts = read(parent / 'cohorts.json')
    write(out / 'cohorts.json', dict(dev=[x for x in cohorts['original300'] if x in ids],
                                     rest=[x for x in cohorts['additional200'] if x in ids]))
    write(out / 'evaluation_only.json', {x: gold[x] for x in ids})
    write(out / 'reference.json', {x: str(read(parent / 'runs' / x / (arm + '.json'))['selected_option']) for x in ids})
    write(out / 'reference_tokens.json', {x: meta[x][arm] for x in ids})
    write(out / 'experiment.json', dict(version=us.UNIT_VERSION, created_at=now(), planned=len(ids), arms=list(ARMS), shard=shard,
        parent=str(parent), source_arm=arm, units=units_total, windows=windows_total, allocator_mib=allocator_mib,
        rows='default scheme (Q4 adaptive) kept_time reader rows: LaViLa captions kept by the Q4 filter, time order',
        split='rule-based literal spans (u_units): subject, action, object, modifiers; concatenation equals the observation',
        judge='one forward pass per unit: the window (question without options, <=8 observations within 20 s with all '
              'their units, <=4 neighbors) is a shared prefix, then "Target unit ID: uK" and {"score": "; the score is the '
              'argmax of the ten digit log-probabilities (ties: lower digit). No generated text. The prefix KV cache is '
              'reused and cropped back after each unit; the gate compares it with an uncached forward pass',
        why_per_unit='v1 scored all units of a window in one JSON; the synthetic gate and diagnostic showed the model '
                     'copying the first digit to every later unit (r1/r2 kept as failures)',
        prompt=us.UNIT_PROMPT,
        dependency='if any unit of a sentence is kept, its subject, action and object are kept (program override, recorded)',
        control='random_t drops the same number of sentences and modifier units as score_t at random (seed question id:t)',
        selection='threshold t* = argmax Dev-300 accuracy of score_t (ties: lower t); Rest-200 reports it', primary=PRIMARY,
        reader=dict(operation=replay_core.READER_OPERATION, presentation='compact view', protocol='strict letter', decoding='greedy'),
        reuse='identical reader inputs within a question are answered once; reuse recorded per arm',
        evaluation_scope='Public labeled questions used repeatedly; diagnostic, not an unseen holdout.',
        failure_policy='No automatic retry. Any invalid generation or runtime error stops the run and is kept.'))
    files = [p for folder in ('script', 'script_core') for p in (ROOT / folder).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py', '.cpp')]
    for source in files + [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    write(out / 'frozen_hashes.json', {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids)))
    return dict(out=str(out), questions=len(ids), units=units_total, windows=windows_total)


def judge(backend, requests, synchronize, check_full=None):
    """Per-unit forward scores for every window of one question."""
    model, processor = backend.load('vlm')
    limit = int(backend.cfg['models']['max_input_tokens'])
    windows, seconds, tokens, forwards = [], 0.0, 0, 0
    for request in requests:
        backend.deadline = time.monotonic() + base.CALL_CAP_SECONDS
        synchronize()
        began = time.monotonic()
        value = us.score_window(model, processor.tokenizer, request, limit,
                                check_full=us.unit_ids(request) if check_full else ())
        synchronize()
        elapsed = time.monotonic() - began
        if elapsed > base.CALL_CAP_SECONDS:
            raise RuntimeError('Unit score window exceeded the per-call cap')
        seconds += elapsed
        tokens += value['input_tokens']
        forwards += value['forwards']
        windows.append(dict(request=request, verdict=value['scores'], logprobs=value['logprobs'],
                            full_checks=value['full_checks'], input_tokens=value['input_tokens'], seconds=elapsed))
    return windows, seconds, tokens, forwards


def score_gate(out, backend, synchronize):
    """Synthetic real-model check of per-unit scoring. No benchmark accuracy is used."""
    rows = [dict(source_id=f'S{i}', text=t, source_text=t, intervals=[[i, i + 1]]) for i, t in enumerate(
        ['C cuts the onion with a knife on the board', 'C looks at the window', 'C puts the onion into the pot with her left hand'])]
    requests = us.requests('What does C cook with?', rows)
    first, _, _, _ = judge(backend, requests, synchronize, check_full=True)
    second, _, _, _ = judge(backend, requests, synchronize)
    scores = us.unit_scores(first)
    cached = {k: v for w in first for k, v in w['logprobs'].items()}
    full = {k: v for w in first for k, v in w['full_checks'].items()}
    gap = max(abs(a - b) for k in cached for a, b in zip(cached[k], full[k]))
    checks = dict(every_unit_scored=all(len(scores[r['source_id']]) == len(u.units(r)) for r in rows),
                  repeated_call_identical=[w['verdict'] for w in first] == [w['verdict'] for w in second],
                  scores_not_all_equal=len({x for v in scores.values() for x in v}) > 1,
                  onion_above_window=max(scores['S0']) > max(scores['S1']),
                  # bf16 numerics may flip an exact near-tie; a flip is accepted only between digits whose cached
                  # log-probabilities are within the same 0.25 tolerance (r3 gate: u2 tied at p=.26/.26)
                  cache_matches_full_argmax_outside_ties=all(
                      abs(cached[k][us.argmax_digit(cached[k])] - cached[k][us.argmax_digit(full[k])]) <= .25 for k in cached),
                  argmax_flips=sum(us.argmax_digit(cached[k]) != us.argmax_digit(full[k]) for k in cached) <= 2,
                  cache_full_logprob_gap_below_0_25=gap < .25)
    passed = all(checks.values())
    write(out / 'validation' / 'score_gate.json', dict(at=now(), passed=passed, checks=checks, scores=scores,
          cache_full_max_logprob_gap=gap, requests=requests, logprobs=cached, full_logprobs=full, benchmark_accuracy_used=False))
    if not passed:
        raise RuntimeError('Unit score functional gate failed')


def decisions_for(rows, scores, uid):
    value = {'unit_all': us.decide(rows, scores, 0)}
    for t in us.THRESHOLDS:
        value[f'score_{t}'] = us.decide(rows, scores, t)
        value[f'random_{t}'] = u.matched_random(rows, value[f'score_{t}'], f'{uid}:{t}')
    return value


def work(out):
    base.verify(out)
    if (out / 'runs').exists():
        raise RuntimeError('Fresh worker refuses to repeat or skip already attempted questions')
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'qa_config.json')
    began = time.monotonic()
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024**2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    details = backend.call('prepare_vlm', {})
    torch.cuda.synchronize()
    write(out / 'setup.json', dict(at=now(), model_load_and_pool_seconds=time.monotonic() - began, details=details,
          physical_pool=status(), model=cfg['models']['vlm'], pid=os.getpid()))
    gate_began = time.monotonic()
    base.functional_gate(out, backend, torch.cuda.synchronize)
    score_gate(out, backend, torch.cuda.synchronize)
    write(out / 'validation' / 'gate_cost.json', dict(seconds=time.monotonic() - gate_began))
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        case, folder = out / 'cases' / uid, out / 'runs' / uid
        question, rows, original = read(case / 'question.json'), read(case / 'rows.json'), read(case / 'original_qa.json')
        def progress(stage):
            write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, arm=stage, question_number=index + 1,
                  completed=index, planned=len(ids), stage_started_unix=time.time(),
                  hard_allowance_seconds=base.CALL_CAP_SECONDS * 80, pid=os.getpid()))
        progress('judge')
        verdicts, seconds, tokens, forwards = judge(backend, us.requests(question['question'], rows), torch.cuda.synchronize)
        write(folder / 'windows.json', [{k: w[k] for k in ('request', 'verdict', 'logprobs', 'input_tokens', 'seconds')} for w in verdicts])
        scores = us.unit_scores(verdicts)
        decisions = decisions_for(rows, scores, uid)
        write(folder / 'decisions.json', dict(scores=scores, keep={a: {s: d['keep'] for s, d in v.items()} for a, v in decisions.items()}))
        answered, reader_seconds = {}, 0.0
        for arm in ARMS:
            progress(arm)
            kept = u.pruned_rows(rows, decisions[arm])
            final = replay_core.reader_input(original, kept)
            key = digest(final)
            if key in answered:
                value = dict(read(folder / (answered[key] + '.json')), reused_from=answered[key])
                value.pop('final_input', None)
            else:
                value = base.answer(backend, final, question['options'], torch.cuda.synchronize)
                reader_seconds += value['seconds']
                answered[key] = arm
            write(folder / (arm + '.json'), dict(value, rows=len(kept), input_hash=key, final_input=final,
                  kept_units=sum(sum(d['keep']) for d in decisions[arm].values())))
        write(folder / 'result.json', dict(question_id=uid, complete=True, at=now(), judge_seconds=seconds,
              judge_input_tokens=tokens, judge_forwards=forwards, windows=len(verdicts), sentences=len(rows),
              units=sum(len(v) for v in scores.values()), reader_seconds=reader_seconds, reader_calls=len(answered),
              histogram={str(s): sum(x == s for v in scores.values() for x in v) for s in range(10)},
              overrides={f'score_{t}': sum(d['overrides'] for d in decisions[f'score_{t}'].values()) for t in us.THRESHOLDS},
              peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        print(json.dumps(dict(at=now(), completed=index + 1, id=uid)), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def compare(a, b, ids, gold):
    fixed = sum(a[x] == gold[x] and b[x] != gold[x] for x in ids)
    lost = sum(b[x] == gold[x] and a[x] != gold[x] for x in ids)
    return dict(correct=sum(a[x] == gold[x] for x in ids), n=len(ids), corrected=fixed, regressed=lost,
                p_exact_mcnemar=exact_mcnemar(fixed, lost), answers_changed=sum(a[x] != b[x] for x in ids))


def report(outs):
    planned, results, gold, reference, ref_tokens, cohorts = [], {}, {}, {}, {}, dict(dev=[], rest=[])
    for out in outs:
        for uid in read(out / 'cohort.json'):
            if uid in planned:
                raise ValueError('Question in two shards: ' + uid)
            planned.append(uid)
            folder = out / 'runs' / uid
            if (folder / 'result.json').exists():
                results[uid] = dict(read(folder / 'result.json'), arms={a: read(folder / (a + '.json')) for a in ARMS})
        gold.update(read(out / 'evaluation_only.json'))
        reference.update(read(out / 'reference.json'))
        ref_tokens.update(read(out / 'reference_tokens.json'))
        for k, v in read(out / 'cohorts.json').items():
            cohorts[k] += v
    ids = [x for x in planned if x in results]
    value = dict(updated_at=now(), version=us.VERSION, planned=len(planned), completed=len(ids),
                 complete=len(ids) == len(planned) > 0, merged_from=[str(o) for o in outs], primary=PRIMARY)
    if ids:
        gold = {x: str(gold[x]) for x in ids}
        groups = dict(all=ids, dev=[x for x in cohorts['dev'] if x in results], rest=[x for x in cohorts['rest'] if x in results])
        pred = {a: {x: str(results[x]['arms'][a]['selected_option']) for x in ids} for a in ARMS}
        pred['kept_time'] = {x: reference[x] for x in ids}
        mean = lambda xs: sum(xs) / len(xs) if xs else None
        value['arms'] = {a: dict(correct={g: sum(pred[a][x] == gold[x] for x in us_) for g, us_ in groups.items()},
            mean_input_tokens=mean([results[x]['arms'][a]['input_tokens'] for x in ids]) if a != 'kept_time'
                else mean([ref_tokens[x]['input_tokens'] for x in ids]),
            mean_rows=mean([results[x]['arms'][a]['rows'] for x in ids]) if a != 'kept_time' else mean([ref_tokens[x]['rows'] for x in ids]),
            mean_kept_units=mean([results[x]['arms'][a]['kept_units'] for x in ids]) if a != 'kept_time' else None)
            for a in ('kept_time', *ARMS)}
        value['unit_all_reproduces_kept_time'] = sum(pred['unit_all'][x] == pred['kept_time'][x] for x in ids)
        dev = groups['dev']
        if dev:
            best = max(us.THRESHOLDS, key=lambda t: (sum(pred[f'score_{t}'][x] == gold[x] for x in dev), -t))
            value['selected_threshold'] = best
            value['paired'] = {name: {g: compare(pred[a], pred[b], us_, gold) for g, us_ in groups.items()} for name, a, b in (
                ('selected_score_vs_random', f'score_{best}', f'random_{best}'),
                ('selected_score_vs_kept_time', f'score_{best}', 'kept_time'),
                ('selected_random_vs_kept_time', f'random_{best}', 'kept_time'),
                ('unit_all_vs_kept_time', 'unit_all', 'kept_time'))}
            rest = value['paired']['selected_score_vs_random']['rest']
            value['primary_met'] = bool(groups['rest']) and rest['corrected'] - rest['regressed'] >= 4 and rest['p_exact_mcnemar'] < .05
        value['by_threshold'] = {t: {g: compare(pred[f'score_{t}'], pred[f'random_{t}'], us_, gold) for g, us_ in groups.items()}
                                 for t in us.THRESHOLDS}
        value['histogram'] = {str(s): sum(results[x]['histogram'][str(s)] for x in ids) for s in range(10)}
        value['units_per_question'] = mean([results[x]['units'] for x in ids])
        value['judge'] = {k: mean([results[x][k] for x in ids]) for k in ('judge_seconds', 'judge_input_tokens', 'judge_forwards')}
        value['reader'] = dict(mean_seconds=mean([results[x]['reader_seconds'] for x in ids]),
                               mean_calls=mean([results[x]['reader_calls'] for x in ids]))
    for out in outs:
        write(out / 'report.json', value)
    return dict(complete=value['complete'], completed=len(ids), planned=len(planned),
                selected_threshold=value.get('selected_threshold'), primary_met=value.get('primary_met'))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    p.add_argument('--out', type=Path, required=True, nargs='+')
    p.add_argument('--parent', type=Path, default=PARENT)
    p.add_argument('--arm', default='kept_time')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--gpu', choices=['0', '1', '2', '3'])
    p.add_argument('--allocator-mib', type=int, default=30720, help='physical pool / allocator cap (resource bound only)')
    a = p.parse_args()
    outs = [x.resolve() for x in a.out]
    if a.command == 'report':
        value = report(outs)
    elif a.command == 'prepare':
        value = prepare(outs[0], a.parent.resolve(), a.arm, a.shard, a.allocator_mib)
    elif a.command == 'verify':
        base.verify(outs[0])
        value = dict(verified=True)
    elif a.command == 'supervise':
        if a.gpu is None:
            p.error('supervise needs an explicit --gpu')
        value = base.supervise(outs[0], a.gpu, entry=ENTRY, summarize=lambda out: report([out]),
                               admission_mib=read(outs[0] / 'qa_config.json')['models']['cuda_allocator_limit_mib'] + 2048)
    else:
        value = work(outs[0])
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
