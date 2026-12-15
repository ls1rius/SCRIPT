"""Unit-level retention experiment on fixed reader rows.

Each observation is split by rule into literal units; the model labels every
unit keep/drop while reading the question (no options) and a time window of
neighbors; the same strict reader then answers from the kept units.

Arms answered per question:
  unit_keep    units the model kept (plus subject/action/object of any kept sentence)
  unit_random  the same number of dropped sentences and dropped modifiers, chosen at random
The unfiltered reference is the parent replay arm the rows were copied from.

  prepare / verify / supervise / report as in the reader replay. `--shard k/n`
  prepares one of n disjoint parts so that several GPUs can run in parallel.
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
from script_core.config import digest
from script_core.q4_reader_replay import atomic_write as write, exact_mcnemar

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_u_unit_replay.py'
ARMS = ('unit_keep', 'unit_random')


def prepare(out, parent, arm, shard, reference=None, reference_arm='human_both', exclude=None, allocator_mib=None):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(parent / 'report.json').get('complete'):
        raise ValueError('Parent replay is not complete')
    base.verify(parent)
    k, n = (int(x) for x in shard.split('/'))
    ids = read(parent / 'cohort.json')
    if reference:   # only questions that have reference descriptions
        if not read(reference / 'report.json').get('complete'):
            raise ValueError('Reference replay is not complete')
        covered = set(read(reference / 'cohort.json'))
        ids = [x for x in ids if x in covered]
    ids = ids[k::n]
    if exclude:   # continuation: questions already published by an earlier root are not repeated
        ids = [x for x in ids if not any((root / 'runs' / x / 'result.json').exists() for root in exclude)]
    out.mkdir(parents=True)
    gold, units_total, windows_total = read(parent / 'evaluation_only.json'), 0, 0
    for uid in ids:
        source = parent / 'cases' / uid
        binding = read(source / 'binding.json')
        original = Path(binding.get('q4_case') or binding['parent_case']) / 'original_qa.json'
        rows = read(source / 'arms' / (arm + '.json'))['rows']
        guide = read(reference / 'cases' / uid / 'arms' / (reference_arm + '.json'))['rows'] if reference else None
        requests = u.requests(read(source / 'question.json')['question'], rows, guide)
        for request in requests:
            u.schema(request)
        if sorted(o['source_id'] for r in requests for o in r['observations']) != sorted(r['source_id'] for r in rows):
            raise ValueError('Windows do not cover the rows once: ' + uid)
        case = out / 'cases' / uid
        write(case / 'rows.json', rows)
        if reference:
            write(case / 'reference.json', guide)
        shutil.copyfile(source / 'question.json', case / 'question.json')
        shutil.copyfile(original, case / 'original_qa.json')
        (case / 'arms').mkdir()
        shutil.copyfile(source / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
        write(case / 'binding.json', dict(parent_replay=str(parent), arm=arm,
              parent_files={str(p): sha(p) for p in (source / 'arms' / (arm + '.json'), source / 'question.json', original)}))
        units_total += sum(len(o['units']) for r in requests for o in r['observations'])
        windows_total += len(requests)
    cfg = read(parent / 'qa_config.json')
    if allocator_mib:   # resource bound only; no method setting changes
        cfg['models'].update(cuda_allocator_limit_mib=allocator_mib, cuda_physical_pool_mib=allocator_mib)
    write(out / 'qa_config.json', cfg)
    write(out / 'cohort.json', ids)
    write(out / 'evaluation_only.json', {x: gold[x] for x in ids})
    write(out / 'reference.json', {x: str(read(parent / 'runs' / x / (arm + '.json'))['selected_option']) for x in ids})
    write(out / 'reference_tokens.json', {x: read(parent / 'rows_meta.json')[x][arm] for x in ids})
    write(out / 'experiment.json', dict(version=u.VERSION, created_at=now(), planned=len(ids), arms=list(ARMS), shard=shard,
        parent=str(parent), source_arm=arm, units=units_total, windows=windows_total,
        reference=dict(root=str(reference), arm=reference_arm, margin_seconds=u.REFERENCE_MARGIN,
            use='shown to the unit judge only, as unnamed reference descriptions of the same time span; never shown to the reader',
            note='oracle-guided diagnostic: the reference is human narration, so this is an upper reference, not a deployable filter') if reference else None,
        continues=[str(root) for root in exclude] if exclude else None,
        allocator_mib=cfg['models']['cuda_allocator_limit_mib'],
        split='rule-based literal spans: subject, action, object, modifiers; concatenation equals the observation',
        judge='model labels every unit keep/drop from the question (no options) and a window of <=8 observations within 20 s plus <=4 neighbors',
        dependency='if any unit of a sentence is kept, its subject, action and object are kept (program override, recorded)',
        control='unit_random drops the same number of sentences and modifier units at random (seeded by question id)',
        reader=dict(operation=replay_core.READER_OPERATION, presentation='compact view', protocol='strict letter', decoding='greedy'),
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


def judge(backend, uid, requests, synchronize):
    """Label every unit. Rows of a batch are independent tensor rows of the same question."""
    verdicts, seconds, tokens = [], 0.0, [0, 0]
    scope = dict(question_id=uid, condition='original_question_only')
    for start in range(0, len(requests), 4):
        subset = requests[start:start + 4]
        packet = dict(scope=scope, operation=u.FILTER, items=[dict(source_id=f'W{start + i}', scope=dict(scope), request=x)
                                                              for i, x in enumerate(subset)])
        backend.deadline = time.monotonic() + base.CALL_CAP_SECONDS
        backend.model_tokens = {}
        synchronize()
        began = time.monotonic()
        response = backend.call(u.BATCH, packet)
        synchronize()
        seconds += time.monotonic() - began
        for item, expected in zip(response['items'], packet['items']):
            if (item['source_id'] != expected['source_id'] or item['request_hash'] != digest(expected['request'])
                    or item.get('parse_error') or not item['ended_normally']):
                raise ValueError('Unit filter row identity/schema/EOS failure')
            verdicts.append(dict(request=expected['request'], verdict=u.validate_verdict(expected['request'], item['data']),
                                 raw=item['raw'], usage=item['usage']))
            tokens[0] += item['usage']['input_tokens']
            tokens[1] += item['usage']['output_tokens']
    return verdicts, seconds, tokens


def unit_gate(out, backend, synchronize):
    """Synthetic real-model check of the unit filter call path. No benchmark accuracy is used."""
    rows = [dict(source_id=f'S{i}', text=t, source_text=t, intervals=[[i, i + 1]]) for i, t in enumerate(
        ['C cuts the onion with a knife on the board', 'C looks at the window', 'C puts the onion into the pot with her left hand'])]
    requests = u.requests('What does C cook with?', rows)
    first, _, _ = judge(backend, 'functional', requests, synchronize)
    second, _, _ = judge(backend, 'functional', requests, synchronize)
    labels = [x['verdict'] for x in first]
    passed = labels == [x['verdict'] for x in second] and all(set(v.values()) <= set(u.LABELS) for v in labels)
    write(out / 'validation' / 'unit_gate.json', dict(at=now(), passed=passed, requests=requests, verdicts=labels,
          checks='legal labels for every unit; identical labels on a repeated call', benchmark_accuracy_used=False))
    if not passed:
        raise RuntimeError('Unit filter functional gate failed')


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
    base.functional_gate(out, backend, torch.cuda.synchronize)
    unit_gate(out, backend, torch.cuda.synchronize)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        case, folder = out / 'cases' / uid, out / 'runs' / uid
        question, rows, original = read(case / 'question.json'), read(case / 'rows.json'), read(case / 'original_qa.json')
        def progress(stage):
            write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, arm=stage, question_number=index + 1,
                  completed=index, planned=len(ids), stage_started_unix=time.time(),
                  hard_allowance_seconds=base.CALL_CAP_SECONDS * 80, pid=os.getpid()))
        progress('judge')
        guide = read(case / 'reference.json') if (case / 'reference.json').exists() else None
        verdicts, seconds, tokens = judge(backend, uid, u.requests(question['question'], rows, guide), torch.cuda.synchronize)
        write(folder / 'windows.json', verdicts)
        labels = {o['source_id']: [x['verdict'][p['id']] for p in o['units']] for x in verdicts for o in x['request']['observations']}
        decisions = {'unit_keep': u.decide(rows, labels)}
        decisions['unit_random'] = u.matched_random(rows, decisions['unit_keep'], uid)
        write(folder / 'decisions.json', decisions)
        for arm in ARMS:
            progress(arm)
            kept = u.pruned_rows(rows, decisions[arm])
            final = replay_core.reader_input(original, kept)
            answer = base.answer(backend, final, question['options'], torch.cuda.synchronize)
            write(folder / (arm + '.json'), dict(answer, rows=len(kept), final_input=final))
        count = lambda arm, pick: sum(pick(d) for d in decisions[arm].values())
        write(folder / 'result.json', dict(question_id=uid, complete=True, at=now(), judge_seconds=seconds,
              judge_input_tokens=tokens[0], judge_output_tokens=tokens[1], windows=len(verdicts), sentences=len(rows),
              units=sum(len(d['keep']) for d in decisions['unit_keep'].values()),
              model_keep=sum(x == 'keep' for d in decisions['unit_keep'].values() for x in d['model']),
              final_keep=count('unit_keep', lambda d: sum(d['keep'])), overrides=count('unit_keep', lambda d: d['overrides']),
              sentences_dropped=count('unit_keep', lambda d: not any(d['keep'])),
              sentences_pruned=count('unit_keep', lambda d: any(d['keep']) and not all(d['keep']))))
        print(json.dumps(dict(at=now(), completed=index + 1, id=uid)), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(outs):
    outs = outs if isinstance(outs, list) else [outs]
    rows, cohort, seen = [], set(), set()
    for out in outs:
        gold, reference, ref_tokens = read(out / 'evaluation_only.json'), read(out / 'reference.json'), read(out / 'reference_tokens.json')
        cohort.update(gold)
        for uid in read(out / 'cohort.json'):
            folder = out / 'runs' / uid
            if (folder / 'result.json').exists():
                if uid in seen:
                    raise ValueError('Question published by two roots: ' + uid)
                seen.add(uid)
                rows.append(dict(read(folder / 'result.json'), gold=str(gold[uid]), reference=reference[uid],
                    reference_tokens=ref_tokens[uid]['input_tokens'], reference_rows=ref_tokens[uid]['rows'],
                    **{arm: read(folder / (arm + '.json')) for arm in ARMS}))
    n, planned = len(rows), len(cohort)
    value = dict(updated_at=now(), version=u.VERSION, planned=planned, completed=n, complete=n == planned and n > 0, arms={})
    if n:
        ok = {arm: [str(r[arm]['selected_option']) == r['gold'] for r in rows] for arm in ARMS}
        ok['unfiltered'] = [r['reference'] == r['gold'] for r in rows]
        value['arms']['unfiltered'] = dict(correct=sum(ok['unfiltered']), accuracy=sum(ok['unfiltered']) / n,
            mean_rows=sum(r['reference_rows'] for r in rows) / n, mean_input_tokens=sum(r['reference_tokens'] for r in rows) / n)
        for arm in ARMS:
            fixed = sum(a and not b for a, b in zip(ok[arm], ok['unfiltered']))
            lost = sum(b and not a for a, b in zip(ok[arm], ok['unfiltered']))
            value['arms'][arm] = dict(correct=sum(ok[arm]), accuracy=sum(ok[arm]) / n,
                mean_rows=sum(r[arm]['rows'] for r in rows) / n, mean_input_tokens=sum(r[arm]['input_tokens'] for r in rows) / n,
                vs_unfiltered=dict(corrected=fixed, regressed=lost, p_exact_mcnemar=exact_mcnemar(fixed, lost),
                    answers_changed=sum(str(r[arm]['selected_option']) != r['reference'] for r in rows)))
        fixed = sum(a and not b for a, b in zip(ok['unit_keep'], ok['unit_random']))
        lost = sum(b and not a for a, b in zip(ok['unit_keep'], ok['unit_random']))
        value['unit_keep_vs_unit_random'] = dict(corrected=fixed, regressed=lost, p_exact_mcnemar=exact_mcnemar(fixed, lost))
        total = lambda key: sum(r[key] for r in rows)
        value['units'] = dict(units=total('units'), model_keep_share=total('model_keep') / total('units'),
            final_keep_share=total('final_keep') / total('units'), program_overrides=total('overrides'),
            sentences=total('sentences'), sentences_dropped=total('sentences_dropped'), sentences_pruned=total('sentences_pruned'))
        value['judge'] = dict(mean_seconds=total('judge_seconds') / n, mean_input_tokens=total('judge_input_tokens') / n,
            mean_output_tokens=total('judge_output_tokens') / n)
    for out in outs:
        write(out / 'report.json', value if len(outs) == 1 else dict(value, merged_from=[str(o) for o in outs]))
    return dict(complete=value['complete'], completed=n, arms={a: v['correct'] for a, v in value['arms'].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    p.add_argument('--out', type=Path, required=True, nargs='+')
    p.add_argument('--parent', type=Path, default=ROOT / 'workdirs/Q4-narration-replay-399-20261112-r1')
    p.add_argument('--arm', default='human_both')
    p.add_argument('--shard', default='0/1')
    p.add_argument('--reference', type=Path, help='narration replay root whose rows guide the judge (never the reader)')
    p.add_argument('--reference-arm', default='human_both')
    p.add_argument('--gpu', choices=['0', '1', '2', '3'])
    p.add_argument('--exclude', type=Path, nargs='+', help='earlier roots of this experiment; their published questions are skipped')
    p.add_argument('--allocator-mib', type=int, help='physical pool / allocator cap (resource bound only)')
    a = p.parse_args()
    outs = [x.resolve() for x in a.out]
    if a.command == 'report':
        value = report(outs)
    elif a.command == 'prepare':
        value = prepare(outs[0], a.parent.resolve(), a.arm, a.shard, a.reference.resolve() if a.reference else None, a.reference_arm,
                        [x.resolve() for x in a.exclude] if a.exclude else None, a.allocator_mib)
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
