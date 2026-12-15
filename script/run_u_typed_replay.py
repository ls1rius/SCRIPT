"""Unit retention with model-extracted typed units (variant B), on fixed reader rows.

Each observation is first extracted by the P extractor, which reads only the
sentence (no question, no options). Its typed values (subject, action, object,
other roles, whole attribute/state/relation records) become the units. The judge
labels every unit keep/drop from the question (no options) and the same time
windows as the literal variant, seeing the source sentence too. The strict
reader then answers from rendered kept units.

Arms answered per question:
  typed_all     every extracted unit rendered, no filtering (isolates extraction/rendering)
  typed_keep    units the model kept (plus subject/action/object of any kept action)
  typed_random  same number of dropped sentences and dropped units, chosen at random
The unfiltered reference is the parent replay arm the rows were copied from.

An extraction that does not parse or does not end normally is recorded as
invalid and its sentence becomes one whole-sentence unit; the count is reported.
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
from script import run_u_unit_replay as literal
from script_core import p_sentence_filter as p
from script_core import q4_reader_replay as replay_core
from script_core import u_units as u
from script_core.config import digest
from script_core.q4_reader_replay import atomic_write as write, exact_mcnemar

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_u_typed_replay.py'
ARMS = ('typed_all', 'typed_keep', 'typed_random')


def prepare(out, parent, arm, shard, allocator_mib=None):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(parent / 'report.json').get('complete'):
        raise ValueError('Parent replay is not complete')
    base.verify(parent)
    k, n = (int(x) for x in shard.split('/'))
    ids = read(parent / 'cohort.json')[k::n]
    out.mkdir(parents=True)
    gold, sentences = read(parent / 'evaluation_only.json'), 0
    for uid in ids:
        source = parent / 'cases' / uid
        binding = read(source / 'binding.json')
        original = Path(binding.get('q4_case') or binding['parent_case']) / 'original_qa.json'
        rows = read(source / 'arms' / (arm + '.json'))['rows']
        if not rows or len({r['source_id'] for r in rows}) != len(rows):
            raise ValueError('Rows missing or repeated: ' + uid)
        for row in rows:
            p.extraction_input(dict(text=row['text']))
        case = out / 'cases' / uid
        write(case / 'rows.json', rows)
        shutil.copyfile(source / 'question.json', case / 'question.json')
        shutil.copyfile(original, case / 'original_qa.json')
        (case / 'arms').mkdir()   # the inherited reader gate borrows its instruction head from here
        shutil.copyfile(source / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
        write(case / 'binding.json', dict(parent_replay=str(parent), arm=arm,
              parent_files={str(x): sha(x) for x in (source / 'arms' / (arm + '.json'), source / 'question.json', original)}))
        sentences += len(rows)
    cfg = read(parent / 'qa_config.json')
    if allocator_mib:   # resource bound only; no method setting changes
        cfg['models'].update(cuda_allocator_limit_mib=allocator_mib, cuda_physical_pool_mib=allocator_mib)
    write(out / 'qa_config.json', cfg)
    write(out / 'cohort.json', ids)
    write(out / 'evaluation_only.json', {x: gold[x] for x in ids})
    write(out / 'reference.json', {x: str(read(parent / 'runs' / x / (arm + '.json'))['selected_option']) for x in ids})
    write(out / 'reference_tokens.json', {x: read(parent / 'rows_meta.json')[x][arm] for x in ids})
    write(out / 'experiment.json', dict(version=u.TYPED_VERSION, extractor=p.VERSION, created_at=now(), planned=len(ids),
        arms=list(ARMS), shard=shard, parent=str(parent), source_arm=arm, sentences=sentences,
        allocator_mib=cfg['models']['cuda_allocator_limit_mib'],
        extraction='P extractor (p_extract, source-only scope): reads only the sentence; identical sentence text reuses one extraction within a worker',
        units='typed values: subject/action/object and other action roles, whole attribute/state/relation/change/result/link records; invalid or empty extraction -> one whole-sentence unit (counted)',
        judge='model labels every unit keep/drop from the question (no options) and the same windows as the literal variant; the source sentence is shown to the judge, not to the reader',
        dependency='if any unit of an action is kept, its subject, action and object are kept (program override, recorded)',
        rendering='kept units of one action joined in source order; records whole; groups joined by "; "',
        control='typed_random drops the same number of sentences and of units within kept sentences at random (seeded by question id)',
        reader=dict(operation=replay_core.READER_OPERATION, presentation='compact view', protocol='strict letter', decoding='greedy'),
        evaluation_scope='Public labeled questions used repeatedly; diagnostic, not an unseen holdout.',
        failure_policy='No automatic retry. Runtime errors and invalid judge output stop the run and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for source in files + [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids)))
    return dict(out=str(out), questions=len(ids), sentences=sentences)


def extract(backend, uid, texts, cache, synchronize):
    """{text: record}; only texts not yet in the worker cache are sent, four per batch."""
    todo = [t for t in dict.fromkeys(texts) if t not in cache]
    seconds, tokens = 0.0, [0, 0]
    scope = dict(question_id=uid, condition='source_only')
    for start in range(0, len(todo), 4):
        subset = todo[start:start + 4]
        packet = dict(scope=scope, operation='p_extract', items=[dict(source_id=f'E{start + i}', scope=dict(scope),
                      request=p.extraction_input(dict(text=t))) for i, t in enumerate(subset)])
        backend.deadline = time.monotonic() + base.CALL_CAP_SECONDS
        backend.model_tokens = {}
        synchronize()
        began = time.monotonic()
        response = backend.call('p_independent_batch', packet)
        synchronize()
        seconds += time.monotonic() - began
        for text, item, expected in zip(subset, response['items'], packet['items']):
            if item['source_id'] != expected['source_id'] or item['request_hash'] != digest(expected['request']):
                raise ValueError('Extraction row identity mismatch')
            valid = item['ended_normally'] and not item['parse_error'] and item['data'] is not None
            data = item['data'] if valid and item['data']['extraction_status'] == 'extracted' else None
            cache[text] = dict(status='extracted' if data else 'unavailable' if valid else 'invalid', data=data,
                               raw=item['raw'], parse_error=item['parse_error'], usage=item['usage'], first_question=uid)
            tokens[0] += item['usage']['input_tokens']
            tokens[1] += item['usage']['output_tokens']
    return dict(new=len(todo), reused=len(set(texts)) - len(todo), seconds=seconds, tokens=tokens)


def typed_gate(out, backend, synchronize):
    """Synthetic real-model check of extraction + typed judging. No benchmark accuracy is used."""
    rows = [dict(source_id=f'S{i}', text=t, source_text=t, intervals=[[i, i + 1]]) for i, t in enumerate(
        ['C cuts the onion with a knife on the board.', 'C looks at the window.', 'C puts the onion into the pot with her left hand.'])]
    cache = {}
    extract(backend, 'functional', [r['text'] for r in rows], cache, synchronize)
    lists = {r['source_id']: u.typed_units(r['text'], cache[r['text']]['data']) for r in rows}
    requests = u.typed_requests('What does C cook with?', rows, lists)
    first, _, _ = literal.judge(backend, 'functional', requests, synchronize)
    second, _, _ = literal.judge(backend, 'functional', requests, synchronize)
    labels = [x['verdict'] for x in first]
    passed = (all(cache[r['text']]['status'] == 'extracted' for r in rows) and labels == [x['verdict'] for x in second]
              and all(any(x['role'] == 'action' for x in lists[r['source_id']]) for r in rows))
    write(out / 'validation' / 'typed_gate.json', dict(at=now(), passed=passed, extraction={t: v for t, v in cache.items()},
          units=lists, requests=requests, verdicts=labels, benchmark_accuracy_used=False,
          checks='every synthetic sentence extracted with an action; legal labels; identical labels on a repeated call'))
    if not passed:
        raise RuntimeError('Typed unit functional gate failed')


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
    sync = torch.cuda.synchronize
    base.functional_gate(out, backend, sync)
    typed_gate(out, backend, sync)
    ids, cache = read(out / 'cohort.json'), {}
    for index, uid in enumerate(ids):
        case, folder = out / 'cases' / uid, out / 'runs' / uid
        question, rows, original = read(case / 'question.json'), read(case / 'rows.json'), read(case / 'original_qa.json')
        def progress(stage):
            write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, arm=stage, question_number=index + 1,
                  completed=index, planned=len(ids), stage_started_unix=time.time(),
                  hard_allowance_seconds=base.CALL_CAP_SECONDS * 80, pid=os.getpid()))
        progress('extract')
        texts = [r['text'] for r in rows]
        extraction = extract(backend, uid, texts, cache, sync)
        lists = {r['source_id']: u.typed_units(r['text'], cache[r['text']]['data']) for r in rows}
        write(folder / 'extraction.json', dict(cost=extraction, records={r['source_id']: dict(text=r['text'], **cache[r['text']])
              for r in rows}, units=lists))
        progress('judge')
        verdicts, seconds, tokens = literal.judge(backend, uid, u.typed_requests(question['question'], rows, lists), sync)
        write(folder / 'windows.json', verdicts)
        labels = {o['source_id']: [x['verdict'][q['id']] for q in o['units']] for x in verdicts for o in x['request']['observations']}
        decisions = {'typed_keep': u.typed_decide(rows, lists, labels)}
        decisions['typed_random'] = u.typed_random(rows, lists, decisions['typed_keep'], uid)
        decisions['typed_all'] = {r['source_id']: dict(keep=[True] * len(lists[r['source_id']])) for r in rows}
        write(folder / 'decisions.json', decisions)
        for arm in ARMS:
            progress(arm)
            kept = u.typed_rows(rows, lists, decisions[arm])
            final = replay_core.reader_input(original, kept)
            answer = base.answer(backend, final, question['options'], sync)
            write(folder / (arm + '.json'), dict(answer, rows=len(kept), final_input=final))
        statuses = [cache[t]['status'] for t in texts]
        keep = decisions['typed_keep']
        write(folder / 'result.json', dict(question_id=uid, complete=True, at=now(),
              extraction_seconds=extraction['seconds'], extraction_input_tokens=extraction['tokens'][0],
              extraction_output_tokens=extraction['tokens'][1], extraction_new=extraction['new'], extraction_reused=extraction['reused'],
              extracted=statuses.count('extracted'), unavailable=statuses.count('unavailable'), invalid=statuses.count('invalid'),
              judge_seconds=seconds, judge_input_tokens=tokens[0], judge_output_tokens=tokens[1], windows=len(verdicts),
              sentences=len(rows), units=sum(len(d['keep']) for d in keep.values()),
              model_keep=sum(x == 'keep' for d in keep.values() for x in d['model']),
              final_keep=sum(sum(d['keep']) for d in keep.values()), overrides=sum(d['overrides'] for d in keep.values()),
              sentences_dropped=sum(not any(d['keep']) for d in keep.values()),
              sentences_pruned=sum(any(d['keep']) and not all(d['keep']) for d in keep.values())))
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
    value = dict(updated_at=now(), version=u.TYPED_VERSION, planned=planned, completed=n, complete=n == planned and n > 0, arms={})
    if n:
        ok = {arm: [str(r[arm]['selected_option']) == r['gold'] for r in rows] for arm in ARMS}
        ok['unfiltered'] = [r['reference'] == r['gold'] for r in rows]
        value['arms']['unfiltered'] = dict(correct=sum(ok['unfiltered']), accuracy=sum(ok['unfiltered']) / n,
            mean_rows=sum(r['reference_rows'] for r in rows) / n, mean_input_tokens=sum(r['reference_tokens'] for r in rows) / n)
        def pair(a, b):
            fixed = sum(x and not y for x, y in zip(ok[a], ok[b]))
            lost = sum(y and not x for x, y in zip(ok[a], ok[b]))
            return dict(corrected=fixed, regressed=lost, p_exact_mcnemar=exact_mcnemar(fixed, lost))
        for arm in ARMS:
            value['arms'][arm] = dict(correct=sum(ok[arm]), accuracy=sum(ok[arm]) / n,
                mean_rows=sum(r[arm]['rows'] for r in rows) / n, mean_input_tokens=sum(r[arm]['input_tokens'] for r in rows) / n,
                vs_unfiltered=dict(pair(arm, 'unfiltered'),
                    answers_changed=sum(str(r[arm]['selected_option']) != r['reference'] for r in rows)))
        value['typed_keep_vs_typed_all'] = pair('typed_keep', 'typed_all')
        value['typed_keep_vs_typed_random'] = pair('typed_keep', 'typed_random')
        total = lambda key: sum(r[key] for r in rows)
        value['extraction'] = dict(sentences=total('sentences'), extracted=total('extracted'), unavailable=total('unavailable'),
            invalid=total('invalid'), new_calls_rows=total('extraction_new'), reused=total('extraction_reused'),
            mean_seconds=total('extraction_seconds') / n, mean_input_tokens=total('extraction_input_tokens') / n,
            mean_output_tokens=total('extraction_output_tokens') / n)
        value['units'] = dict(units=total('units'), model_keep_share=total('model_keep') / total('units'),
            final_keep_share=total('final_keep') / total('units'), program_overrides=total('overrides'),
            sentences=total('sentences'), sentences_dropped=total('sentences_dropped'), sentences_pruned=total('sentences_pruned'))
        value['judge'] = dict(mean_seconds=total('judge_seconds') / n, mean_input_tokens=total('judge_input_tokens') / n,
            mean_output_tokens=total('judge_output_tokens') / n)
    for out in outs:
        write(out / 'report.json', value if len(outs) == 1 else dict(value, merged_from=[str(o) for o in outs]))
    return dict(complete=value['complete'], completed=n, arms={a: v['correct'] for a, v in value['arms'].items()})


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    a.add_argument('--out', type=Path, required=True, nargs='+')
    a.add_argument('--parent', type=Path, default=ROOT / 'workdirs/Q4-narration-replay-399-20261112-r1')
    a.add_argument('--arm', default='human_both')
    a.add_argument('--shard', default='0/1')
    a.add_argument('--allocator-mib', type=int)
    a.add_argument('--gpu', choices=['0', '1', '2', '3'])
    x = a.parse_args()
    outs = [o.resolve() for o in x.out]
    if x.command == 'report':
        value = report(outs)
    elif x.command == 'prepare':
        value = prepare(outs[0], x.parent.resolve(), x.arm, x.shard, x.allocator_mib)
    elif x.command == 'verify':
        base.verify(outs[0])
        value = dict(verified=True)
    elif x.command == 'supervise':
        if x.gpu is None:
            a.error('supervise needs an explicit --gpu')
        value = base.supervise(outs[0], x.gpu, entry=ENTRY, summarize=lambda out: report([out]),
                               admission_mib=read(outs[0] / 'qa_config.json')['models']['cuda_allocator_limit_mib'] + 2048)
    else:
        value = work(outs[0])
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
