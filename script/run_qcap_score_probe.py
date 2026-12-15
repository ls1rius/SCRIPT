"""Scheme R (0-9 contribution levels) on the Qwen-written narrations of plan C, 500 questions.

Pool: the qcap rows of vlm-captions-C (all generated narration lines of the clip).
Scores: script_core/observation_scores (Qwen2.5-VL-7B, greedy digit 0..9, original question and
SCRIPT local windows only; options never shown). Reader: the same letter scorer as plan C.

Arms (all from the same pool):
  qcap            all rows (reproduces plan C scores; control)
  ranked          highest levels first, temporal spread inside a level, within FRACTION of the
                  evidence tokens; read in chronological order
  uniform         same budget, temporal-uniform priority (control for ranked)
  labeled         all rows, each prefixed with its level "(relevance s/9)"
  ranked_frames / uniform_frames / qcap_frames   the same with the 16 uniform frames

  prepare   CPU. One shard; freezes rows, questions and frames from the plan C roots.
  supervise One GPU lease (explicit --gpu), runs `work`.
  report    CPU. One or more shard roots; gold labels are read only here.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_reader_calibration as calib
from script import run_frame_probe as probe
from script import run_observation_score_probe as rprobe
from script_core import observation_scores as score
from script_core import frame_probe as fp
from script_core import vlm_captions as vc
from script_core.q4_reader_replay import atomic_write as write, reader_input

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_qcap_score_probe.py'
VERSION = 'R-qcap-score-0to9-v1'
def _work_dir():
    # Frozen runtime copies live at <workdirs>/<run>/runtime, where ROOT/'workdirs' does not exist.
    work = ROOT / 'workdirs'
    return work if work.exists() else ROOT.parent.parent


WORK = _work_dir()
PLAN_C = [WORK / 'vlm-captions-C-500-20261114-r1-s0', WORK / 'vlm-captions-C-500-20261114-r1-s1']
FRAME_PROBE = WORK / 'frame-probe-A-500-20261113-r1'
FRACTION = 0.60
TEXT_ARMS = ('qcap', 'ranked', 'uniform', 'labeled')
FRAME_ARMS = ('qcap_frames', 'ranked_frames', 'uniform_frames')
ARMS = TEXT_ARMS + FRAME_ARMS
ALLOCATOR_MIB, ADMISSION_MIB = 30720, 32768


def labeled_rows(rows, levels):
    out = []
    for r in rows:
        text = f"(relevance {levels[r['source_id']]}/9) {r['text']}"
        out.append(dict(r, text=text, source_text=text, body_offset=0))
    return out


def prepare(out, source):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(source / 'report.json').get('complete'):
        raise ValueError('Plan C root is not complete')
    base.verify(source)
    ids = read(source / 'cohort.json')
    out.mkdir(parents=True)
    for uid in ids:
        case, src = out / 'cases' / uid, source / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        files = [src / 'question.json', src / 'original_qa.json', src / 'frames.json',
                 src / 'arms' / 'kept_time.json', src / 'arms' / 'question_only.json',
                 source / 'runs' / uid / 'qcap_input.json', source / 'runs' / uid / 'scores.json']
        for f in files[:3]:
            shutil.copyfile(f, case / f.name)
        for f in files[3:5]:
            shutil.copyfile(f, case / 'arms' / f.name)
        shutil.copyfile(files[5], case / 'qcap_input.json')
        qcap = read(case / 'qcap_input.json')
        vc.check_rows(qcap['rows'])
        if reader_input(read(case / 'original_qa.json'), qcap['rows']) != qcap['final_input']:
            raise ValueError('qcap reader input cannot be rebuilt: ' + uid)
        windows = score.windows(read(case / 'question.json')['question'], qcap['rows'])
        for w in windows:
            score.schema(w)
        if Counter(o['source_id'] for w in windows for o in w['observations']) != Counter(
                r['source_id'] for r in qcap['rows']):
            raise ValueError('Invalid score window coverage for ' + uid)
        write(case / 'plan_c_scores.json', {a: read(files[6])[a]['normalized'] for a in ('qcap', 'qcap_frames')})
        write(case / 'binding.json', dict(parent=str(source), parent_files={str(f): sha(f) for f in files}))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(source / name, out / name)
    cfg = read(source / 'qa_config.json')
    cfg['models']['cuda_allocator_limit_mib'] = cfg['models']['cuda_physical_pool_mib'] = ALLOCATOR_MIB
    write(out / 'qa_config.json', cfg)
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), planned=len(ids), parent=str(source),
        score=dict(module='script_core/observation_scores.py', prompt=score.PROMPT, levels='0..9 digit enum, greedy',
                   inputs='original question + SCRIPT local windows of the qcap rows; no options, no gold'),
        budget_fraction_of_evidence_tokens=FRACTION, arms=ARMS,
        reader='letter scoring as frame-probe-A-v1 / vlm-captions-C-v1 (renormalized log-probs of A..E)',
        primary='ranked vs uniform on Rest-200 (>= 4 more correct, exact McNemar p < .05)',
        secondary='ranked vs qcap, labeled vs qcap, ranked_frames vs uniform_frames and vs qcap_frames',
        evaluation_scope='Public labeled questions; diagnostic, not an unseen holdout.',
        failure_policy='No automatic retry. Errors stop the run and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids)))
    return dict(out=str(out), questions=len(ids))


def work(out):
    base.verify(out)
    if (out / 'runs').exists():
        raise RuntimeError('Fresh worker refuses to repeat or skip already attempted questions')
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'qa_config.json')
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024**2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    details = backend.call('prepare_vlm', {})
    sync = torch.cuda.synchronize
    sync()
    write(out / 'setup.json', dict(at=now(), details=details, physical_pool=status(), pid=os.getpid()))
    base.functional_gate(out, backend, sync)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(out, scorer)
    _, processor = backend.load('vlm')
    frame_scorer = probe.FrameScorer(scorer, processor)
    probe.frame_gate(out, scorer, frame_scorer)
    rprobe.score_gate(out, backend, sync)

    def count_tokens(final):
        messages = [dict(role='system', content=final['head']), dict(role='user', content=final['prompts'][0])]
        return len(processor.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, question_number=index + 1,
              completed=index, planned=len(ids), stage_started_unix=time.time(), hard_allowance_seconds=900,
              pid=os.getpid()))
        case, folder = out / 'cases' / uid, out / 'runs' / uid
        q, original = read(case / 'question.json'), read(case / 'original_qa.json')
        qcap = read(case / 'qcap_input.json')
        rows = qcap['rows']
        levels, cost = rprobe.judge(backend, uid, score.windows(q['question'], rows), sync, folder / 'windows')
        if set(levels) != {r['source_id'] for r in rows}:
            raise ValueError('Scores do not cover the pool exactly')
        empty = count_tokens(read(case / 'arms' / 'question_only.json')['final_input'])
        full = count_tokens(qcap['final_input'])
        budget = empty + int(FRACTION * (full - empty))
        chosen = {}
        for arm, order in (('ranked', score.rank(rows, levels)),
                           ('uniform', list(score.temporal_priority(list(range(len(rows))))))):
            chosen[arm] = score.fit_budget(original, rows, order, budget, count_tokens)
        labeled = labeled_rows(rows, levels)
        finals = dict(qcap=qcap['final_input'], ranked=chosen['ranked'][1], uniform=chosen['uniform'][1],
                      labeled=reader_input(original, labeled))
        frames = read(case / 'frames.json')
        images = frame_scorer.images(frames)
        sync()
        t0 = time.monotonic()
        value = {a: scorer.letters_of(finals[a]) for a in TEXT_ARMS}
        for a in FRAME_ARMS:
            value[a] = frame_scorer.letters(finals[a[:-len('_frames')]], frames, images)
        sync()
        reference = read(case / 'plan_c_scores.json')
        value.update(question_id=uid, complete=True, at=now(), levels=levels, score_cost=cost, budget=budget,
                     empty_tokens=empty, full_tokens=full, reader_seconds=time.monotonic() - t0,
                     selected={a: [r['source_id'] for r in chosen[a][0]] for a in chosen},
                     plan_c_reproduced={a: fp.argmax(value[a]['normalized']) == fp.argmax(reference[a])
                                        for a in ('qcap', 'qcap_frames')})
        write(folder / 'result.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, rows=len(rows), score_seconds=round(cost['seconds'], 1))),
              flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(*roots):
    roots = [Path(r) for r in roots]
    results, planned = {}, []
    for r in roots:
        for uid in read(r / 'cohort.json'):
            if uid in planned:
                raise ValueError('Question in two shards: ' + uid)
            planned.append(uid)
            p = r / 'runs' / uid / 'result.json'
            if p.exists():
                results[uid] = read(p)
    complete = len(results) == len(planned)
    value = dict(updated_at=now(), version=VERSION, planned=len(planned), completed=len(results), complete=complete,
                 merged_from=[str(r) for r in roots])
    if results:
        gold = read(FRAME_PROBE / 'evaluation_only.json')
        cohorts = read(FRAME_PROBE / 'cohorts.json')
        ids = [u for u in read(FRAME_PROBE / 'cohort.json') if u in results]
        groups = dict(all=ids, dev=[u for u in cohorts['dev'] if u in results],
                      rest=[u for u in cohorts['rest'] if u in results])
        pred = {a: {u: fp.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        pairs = [('ranked', 'uniform'), ('ranked', 'qcap'), ('uniform', 'qcap'), ('labeled', 'qcap'),
                 ('ranked_frames', 'uniform_frames'), ('ranked_frames', 'qcap_frames'), ('uniform_frames', 'qcap_frames')]
        value['paired'] = {f'{a}__vs__{b}': {g: fp.compare(pred[a], pred[b], us, gold) for g, us in groups.items()}
                           for a, b in pairs}
        value['plan_c_reproduced'] = {a: sum(results[u]['plan_c_reproduced'][a] for u in ids) for a in ('qcap', 'qcap_frames')}
        mean = lambda xs: sum(xs) / len(xs)
        value['mean_tokens'] = {a: mean([results[u][a]['tokens'] for u in ids]) for a in ARMS}
        value['mean_rows'] = dict(pool=mean([len(results[u]['levels']) for u in ids]),
                                  **{a: mean([len(results[u]['selected'][a]) for u in ids]) for a in ('ranked', 'uniform')})
        value['level_histogram'] = dict(sorted(Counter(s for u in ids for s in results[u]['levels'].values()).items()))
        value['mean_distinct_levels'] = mean([len(set(results[u]['levels'].values())) for u in ids])
        value['mean_score_cost'] = {k: mean([results[u]['score_cost'][k] for u in ids])
                                    for k in ('seconds', 'input_tokens', 'output_tokens')}
        value['primary'] = read(roots[0] / 'experiment.json')['primary']
    for r in roots:
        write(r / 'report.json', value)
    return dict(complete=complete, completed=len(results), planned=len(planned))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    a.add_argument('--out', type=Path, required=True, nargs='+')
    a.add_argument('--shard', type=int, choices=(0, 1))
    a.add_argument('--gpu', choices=['0', '1', '2', '3'])
    x = a.parse_args()
    outs = [o.resolve() for o in x.out]
    if x.command == 'report':
        value = report(*outs)
    else:
        out = outs[0]
        if x.command == 'prepare':
            value = prepare(out, PLAN_C[x.shard].resolve())
        elif x.command == 'verify':
            base.verify(out)
            value = dict(verified=True)
        elif x.command == 'supervise':
            if x.gpu is None:
                a.error('supervise needs an explicit --gpu')
            value = base.supervise(out, x.gpu, entry=ENTRY, summarize=lambda o: report(o), admission_mib=ADMISSION_MIB)
        else:
            value = work(out)
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
