"""Scheme W-L3: temporal quadruples on the W-L2 scene memory (method in script_core/scene_memory_tkg.py).

  prepare   CPU. Clips, captions, coarse memory, keyframes and the W-L2 word look-up are copied from the
            prepared W-L2 run (its scores are not needed); spans and temporal look-ups are added; freeze.
  supervise --shard i --shards n --gpu 0123   (shared-GPU admission, waits for memory, no automatic retry)
  report    CPU. Gold labels are read only here.
No text generation: reader scoring only.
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
from script import run_reader_calibration as calib
from script import run_frame_probe as probe
from script import run_frame_clean as clean
from script import run_frame_sim as rfs
from script.run_scene_memory_lavila import frames_at
from script_core import scene_memory_lavila as lm
from script_core import scene_memory_tkg as tk
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_scene_memory_tkg.py'
SOURCE = clean.WORK / 'WL2-lavila-scene-memory-all-objects-500-20261127-r1'
CATEGORIES = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema/categories.json')
SHARED = ('qonly+key', 'full+key', 'lmem', 'lmem+key', 'mrelook_text')


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    exp = read(SOURCE / 'experiment.json')
    if exp['version'] != lm.VERSION2:
        raise ValueError('source is not a W-L2 run')
    for rel, expected in read(SOURCE / 'frozen_hashes.json').items():
        if rel.startswith(('clips/', 'cases/')) and sha(SOURCE / rel) != expected:
            raise ValueError('W-L2 prepared file changed: ' + rel)
    began = time.monotonic()
    ids = read(SOURCE / 'cohort.json')
    order = read(SOURCE / 'clip_order.json')
    out.mkdir(parents=True)
    (out / 'clips').mkdir()
    rules, cues, same, span_len, rel_n = {}, {}, 0, [], 0
    for i, _ in enumerate(order):
        clip = read(SOURCE / 'clips' / f'{i:03d}.json')
        bounds = [tuple(b) for b in clip['bounds']]
        caps = {int(k): v for k, v in clip['captions'].items()}
        scenes = tk.build_memory_t(caps, bounds)
        if [dict(entities=s['entities'], relations=s['relations']) for s in scenes] != clip['lavila_memory']:
            raise ValueError('temporal memory differs from the W-L2 memory')
        if lm.render_memory(bounds, scenes, caps) != clip['memory_text']:
            raise ValueError('W-L2 memory text not reproduced')
        for s in scenes:
            for (_, n), (a, b) in zip(s['relations'], s['spans']):
                if not (a <= b and b - a + 1 >= n):
                    raise ValueError('bad span')
                span_len.append(b - a + 1); rel_n += 1
        write(out / 'clips' / f'{i:03d}.json', dict(clip, temporal_memory=scenes,
                                                    temporal_memory_text=tk.render_memory_t(bounds, scenes, caps)))
        for u in clip['questions']:
            shutil.copytree(SOURCE / 'cases' / u, out / 'cases' / u)
            case = out / 'cases' / u
            word_targets = read(case / 'plan_wl.json')['memory_targets']
            targets, info = tk.temporal_targets(read(case / 'question.json')['question'], scenes, word_targets,
                                                caps, bounds)
            write(case / 'plan_t.json', dict(targets=targets, word_targets=word_targets, **info))
            rules[info['rule']] = rules.get(info['rule'], 0) + 1
            for c in info['cues']:
                cues[c] = cues.get(c, 0) + 1
            same += targets == sorted(word_targets)
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json', 'clip_order.json'):
        shutil.copyfile(SOURCE / name, out / name)
    cat = {row[1]: row[3] for row in read(CATEGORIES)}
    write(out / 'subsets.json', dict(
        temporal_cue=[u for u in ids if read(out / 'cases' / u / 'plan_t.json')['rule'] != 'none'],
        changed_targets=[u for u in ids if (lambda p: p['targets'] != sorted(p['word_targets']))(
            read(out / 'cases' / u / 'plan_t.json'))],
        category_change_compare=[u for u in ids if 5 in [int(x) for x in (cat[u] if isinstance(cat[u], list) else [cat[u]])]]))
    summary = dict(clips=len(order), rules=rules, cue_counts=cues, targets_same_as_word_lookup=same,
                   relations=rel_n, mean_relation_span_seconds=round(sum(span_len) / rel_n, 2),
                   subset_sizes={k: len(v) for k, v in read(out / 'subsets.json').items()},
                   prepare_seconds_cpu=round(time.monotonic() - began, 1))
    write(out / 'experiment.json', dict(
        version=tk.VERSION, scheme='W-L3', created_at=now(), entry=ENTRY, planned=len(ids), arms=list(tk.ARMS),
        source=str(SOURCE), settings=dict(support=lm.SUPPORT, max_entities=lm.MAX_ENTITIES2,
                                          max_relations=lm.MAX_RELATIONS2, frame_height=252),
        notes=['clips, captions, coarse memory, keyframes and the word look-up (mrelook_text) are W-L2\'s; '
               'the memory content is checked identical, only relation time spans are added',
               'tmem: relations shown with (count, first-last second in the scene)',
               'trelook_text: scenes chosen by temporal cues of the question (no options); without a cue the '
               'W-L2 word look-up is used and the mrelook_text score is copied (identical input)',
               'tboth_text: time shown + temporal look-up',
               'all look-up arms attach caption lines only and use the scene keyframes (no extra frames)'],
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in tk.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300, all 500, temporal-cue '
                  'questions, questions whose scenes changed, and the change/compare category also reported)',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'many comparisons; no multiple-comparison correction',
                  'cue lists and rules were fixed before any scoring, from question text only'],
        resource=dict(admission_mib=base.ADMISSION_MIB, physical_pool_mib=base.POOL_MIB),
        failure_policy='No automatic retry. Errors stop the worker and are kept.', **summary))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), **summary)


def work(out, shard, shards):
    clean.verify(out)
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
    ids = read(out / 'cohort.json')
    shutil.copytree(out / 'cases' / ids[0], gate / 'cases' / ids[0])
    write(gate / 'cohort.json', [ids[0]])
    base.functional_gate(gate, backend, sync)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(gate, scorer)
    _, processor = backend.load('vlm')
    frame_scorer = probe.FrameScorer(scorer, processor)
    probe.frame_gate(gate, scorer, frame_scorer)
    limit = int(cfg['models']['max_input_tokens'])
    order = read(out / 'clip_order.json')
    mine = list(range(len(order)))[shard::shards]
    planned = sum(len(read(out / 'clips' / f'{i:03d}.json')['questions']) for i in mine)
    done = 0
    for i in mine:
        clip = read(out / 'clips' / f'{i:03d}.json')
        bounds = [tuple(b) for b in clip['bounds']]
        caps = {int(k): v for k, v in clip['captions'].items()}
        scenes, tscenes = clip['lavila_memory'], clip['temporal_memory']
        for qi, uid in enumerate(clip['questions']):
            write(folder / 'progress.json', dict(at=now(), state='running', clip=clip['clip'], question_id=uid,
                  completed=done, planned=planned, stage_started_unix=time.time(), hard_allowance_seconds=900,
                  pid=os.getpid()))
            case = out / 'cases' / uid
            plan = read(case / 'plan_t.json')
            qonly = read(case / 'arms' / 'question_only.json')['final_input']
            full = read(case / 'arms' / 'full180_time.json')['final_input']
            inp = dict(
                lmem=lm.memory_input(qonly, lm.render_memory(bounds, scenes, caps)),
                tmem=lm.memory_input(qonly, tk.render_memory_t(bounds, tscenes, caps)),
                mrelook=lm.memory_input(qonly, lm.render_memory(bounds, scenes, caps, plan['word_targets'])),
                trelook=lm.memory_input(qonly, lm.render_memory(bounds, scenes, caps, plan['targets'])),
                tboth=lm.memory_input(qonly, tk.render_memory_t(bounds, tscenes, caps, plan['targets'])))
            sync(); t0 = time.monotonic()
            frames = frames_at(read(case / 'plan_wl.json')['frames'], clip['keyframes'])
            key = (frames, frame_scorer.images(frames))
            value = dict(question_id=uid, clip=clip['clip'], question_index_in_clip=qi, rule=plan['rule'])
            value['qonly+key'] = frame_scorer.letters(qonly, *key)
            value['full+key'] = frame_scorer.letters(full, *key)
            value['lmem'] = scorer.letters_of(inp['lmem'])
            value['lmem+key'] = frame_scorer.letters(inp['lmem'], *key)
            value['tmem'] = scorer.letters_of(inp['tmem'])
            value['tmem+key'] = frame_scorer.letters(inp['tmem'], *key)
            value['mrelook_text'] = frame_scorer.letters(inp['mrelook'], *key)
            copied = inp['trelook'] == inp['mrelook']
            value['trelook_text'] = value['mrelook_text'] if copied else frame_scorer.letters(inp['trelook'], *key)
            value['tboth_text'] = frame_scorer.letters(inp['tboth'], *key)
            sync()
            if max(v['tokens'] for v in value.values() if isinstance(v, dict) and 'tokens' in v) > limit:
                raise ValueError('Capacity exceeded')
            value.update(trelook_copied_from_mrelook=copied, scoring_seconds=time.monotonic() - t0, complete=True,
                         at=now(), peak_allocated_bytes=torch.cuda.max_memory_allocated())
            dest = folder / 'runs' / uid
            dest.mkdir(parents=True)
            write(dest / 'inputs.json', inp)
            write(dest / 'scores.json', value)
            done += 1
            print(json.dumps(dict(shard=shard, completed=done, id=uid, score_s=round(value['scoring_seconds'], 1))),
                  flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=done, planned=planned, pid=os.getpid()))


def report(out):
    results = {}
    for f in out.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        if r['question_id'] in results:
            raise ValueError('Question done twice')
        results[r['question_id']] = r
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=tk.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: {a: results[u][a]['normalized'] for a in tk.ARMS} for u in ids}
        value.update(tk.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], read(out / 'subsets.json')))
        w = {}
        for f in SOURCE.glob('shards/s*/runs/*/scores.json'):
            r = read(f); w[r['question_id']] = r
        both = [u for u in ids if u in w]
        value['agreement_with_wl2'] = dict(questions=len(both), **{
            a: sum(rfs.fs.argmax(results[u][a]['normalized']) == rfs.fs.argmax(w[u][a]['normalized']) for u in both)
            for a in SHARED})
    if results:
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in tk.ARMS}
        value['mean_scoring_seconds'] = sum(r['scoring_seconds'] for r in rs) / len(rs)
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('prepare').add_argument('--out', type=Path, required=True)
    sub.add_parser('report').add_argument('--out', type=Path, required=True)
    w = sub.add_parser('work')
    w.add_argument('--out', type=Path, required=True)
    w.add_argument('--shard', type=int, required=True); w.add_argument('--shards', type=int, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True)
    v.add_argument('--shard', type=int, default=0); v.add_argument('--shards', type=int, default=1)
    v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out), indent=1))
    elif a.cmd == 'work':
        work(out, a.shard, a.shards)
    elif a.cmd == 'supervise':
        clean.ENTRY = ENTRY
        clean.supervise(out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
