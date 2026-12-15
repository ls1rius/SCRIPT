"""Scheme W-L: scheme W with LaViLa-caption scene memory (method in script_core/scene_memory_lavila.py).

  prepare   CPU. Scenes, keyframes, online uniform, target / control scenes and re-look seconds are copied
            from the finished scheme W run; memory is built from the archived LaViLa captions; freeze.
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
from script_core import scene_memory_lavila as lm
from script_core import scene_memory as sm
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_scene_memory_lavila.py'
SOURCE = clean.WORK / 'W-online-scene-memory-500-20261127-r1'


def frames_at(plan_frames, seconds):
    by = {f['time']: f for f in plan_frames}
    return [by[t] for t in sorted(seconds)]


def prepare(out, variant='v1'):
    v2 = variant == 'v2'
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(SOURCE / 'report.json').get('complete'):
        raise ValueError('scheme W is not complete')
    began = time.monotonic()
    ids = read(SOURCE / 'cohort.json')
    order = read(SOURCE / 'clip_order.json')
    out.mkdir(parents=True)
    (out / 'clips').mkdir()
    mismatch, ents, rels, empty, scenes_n = 0, [], [], 0, 0
    for i, c in enumerate(order):
        clip = read(SOURCE / 'clips' / f'{i:03d}.json')
        caps = lm.captions(read(SOURCE / 'cases' / clip['questions'][0] / 'arms' / 'full180_time.json')['final_input'])
        for u in clip['questions'][1:]:
            other = lm.captions(read(SOURCE / 'cases' / u / 'arms' / 'full180_time.json')['final_input'])
            mismatch += other != caps
        bounds = [tuple(b) for b in clip['bounds']]
        scenes = (lm.build_memory_v2 if v2 else lm.build_memory)(caps, bounds)
        for s in scenes:
            ents.append(len(s['entities'])); rels.append(len(s['relations']))
            empty += not s['entities'] and not s['relations']
        scenes_n += len(scenes)
        write(out / 'clips' / f'{i:03d}.json', dict(clip, captions={str(k): v for k, v in caps.items()},
                                                    lavila_memory=scenes,
                                                    memory_text=lm.render_memory(bounds, scenes, caps)))
    retrieval = dict(level1=0, level2=0, level3=0, same_as_clip=0, questions=0, words_not_found=0, words=0)
    for i, c in enumerate(order):
        clip = read(out / 'clips' / f'{i:03d}.json')
        for u in clip['questions']:
            shutil.copytree(SOURCE / 'cases' / u, out / 'cases' / u)
            if not v2:
                continue
            case = out / 'cases' / u
            plan = read(case / 'plan_w.json')
            question = read(case / 'question.json')['question']
            bounds = [tuple(b) for b in clip['bounds']]
            caps = {int(k): v for k, v in clip['captions'].items()}
            targets, info = lm.memory_targets(question, clip['lavila_memory'], plan['targets'], caps, bounds)
            secs = sm.relook_seconds(bounds, targets, set(clip['keyframes']))
            have = {f['time'] for f in plan['frames']}
            frames = plan['frames'] + rfs.frame_list(u, sorted({t for v in secs.values() for t in v} - have))
            write(case / 'plan_wl.json', dict(memory_targets=targets, memory_seconds={str(k): v for k, v in secs.items()},
                                              retrieval=info, frames=sorted(frames, key=lambda f: f['time'])))
            retrieval['questions'] += 1
            retrieval[f"level{info['level']}"] += 1
            retrieval['same_as_clip'] += sorted(targets) == sorted(plan['targets'])
            retrieval['words'] += len(info['question_words']); retrieval['words_not_found'] += len(info['not_found'])
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json', 'clip_order.json'):
        shutil.copyfile(SOURCE / name, out / name)
    summary = dict(variant=variant, retrieval=retrieval if v2 else None, clips=len(order), scenes=scenes_n, caption_mismatch_questions_in_clips=mismatch,
                   mean_entities_per_scene=round(sum(ents) / scenes_n, 2),
                   mean_relations_per_scene=round(sum(rels) / scenes_n, 2), empty_scenes=empty,
                   prepare_seconds_cpu=round(time.monotonic() - began, 1))
    write(out / 'experiment.json', dict(
        version=lm.VERSION2 if v2 else lm.VERSION, scheme='W-L2' if v2 else 'W-L', created_at=now(), entry=ENTRY,
        planned=len(ids), arms=list(lm.ARMS2 if v2 else lm.ARMS),
        reuse_arm=lm.REUSE_ARM, source=str(SOURCE),
        settings=dict(support=lm.SUPPORT, max_entities=lm.MAX_ENTITIES2 if v2 else lm.MAX_ENTITIES,
                      max_relations=lm.MAX_RELATIONS2 if v2 else lm.MAX_RELATIONS, variant=variant,
                      frame_height=252),
        notes=['scenes, keyframes, online uniform, target/control scenes and re-look seconds are scheme W\'s',
               'memory = rule units of LaViLa captions per scene (objects named >= SUPPORT times over the clip); '
               'no model writes text in this scheme',
               'look-up = verbatim LaViLa caption lines of the target scenes (lrelook_text), plus scheme W re-look '
               'frames (lrelook); control = the same on scheme W random scenes',
               'memory captions are those of the first question of a clip; mismatching captions inside clips '
               'are counted'],
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in lm.comparisons(v2)],
        v2_notes=['memory keeps every object head, coordinated objects, and tool/place heads of modifiers '
                  '(with/on/from/in/...; clause starters while/for/after/before skipped); non-C subjects kept',
                  'mrelook_text / mrelook: coarse-to-fine look-up with question words (no options): level 1 coarse '
                  'scene memory, level 2 raw caption lines of every scene for words missing from the memory, level 3 '
                  'scheme W CLIP targets; the looked-up scenes get their caption lines attached (fill-in)',
                  'reuse in v2: later questions of a clip read the memory with the scenes filled in by earlier '
                  'questions\' coarse-to-fine look-ups'] if v2 else None,
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300, all 500 also reported); '
                  'selective look-up threshold on reader margin chosen on Dev-300',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'many comparisons; no multiple-comparison correction'],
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
    v2 = read(out / 'experiment.json').get('settings', {}).get('variant') == 'v2'
    order = read(out / 'clip_order.json')
    mine = list(range(len(order)))[shard::shards]
    planned = sum(len(read(out / 'clips' / f'{i:03d}.json')['questions']) for i in mine)
    done = 0
    for i in mine:
        clip = read(out / 'clips' / f'{i:03d}.json')
        bounds = [tuple(b) for b in clip['bounds']]
        caps = {int(k): v for k, v in clip['captions'].items()}
        scenes = clip['lavila_memory']
        looked_before = set()
        for qi, uid in enumerate(clip['questions']):
            write(folder / 'progress.json', dict(at=now(), state='running', clip=clip['clip'], question_id=uid,
                  completed=done, planned=planned, stage_started_unix=time.time(), hard_allowance_seconds=900,
                  pid=os.getpid()))
            case = out / 'cases' / uid
            plan = read(case / 'plan_w.json')
            pf = plan['frames']
            if v2:
                plan_l = read(case / 'plan_wl.json')
                pf = plan_l['frames']
            qonly = read(case / 'arms' / 'question_only.json')['final_input']
            full = read(case / 'arms' / 'full180_time.json')['final_input']
            mem = lm.memory_input(qonly, lm.render_memory(bounds, scenes, caps))
            looked = {k: lm.memory_input(qonly, lm.render_memory(bounds, scenes, caps, plan[s]))
                      for k, s in (('lrelook', 'targets'), ('lcontrol', 'control'))}
            sync(); t0 = time.monotonic()

            def img(frames):
                return frames, frame_scorer.images(frames)
            u16 = img(read(case / 'frames.json'))
            key = img(frames_at(pf, clip['keyframes']))
            ou = img(frames_at(pf, clip['online_uniform']))
            look = {k: img(frames_at(pf, set(clip['keyframes']) | {t for v in plan[f'{s}_seconds'].values() for t in v}))
                    for k, s in (('lrelook', 'relook'), ('lcontrol', 'control'))}
            value = dict(question_id=uid, clip=clip['clip'], question_index_in_clip=qi)
            value['qonly'] = scorer.letters_of(qonly)
            value['full'] = scorer.letters_of(full)
            value['qonly+uniform16'] = frame_scorer.letters(qonly, *u16)
            value['full+uniform16'] = frame_scorer.letters(full, *u16)
            value['qonly+key'] = frame_scorer.letters(qonly, *key)
            value['qonly+online_uniform'] = frame_scorer.letters(qonly, *ou)
            value['full+key'] = frame_scorer.letters(full, *key)
            value['full+online_uniform'] = frame_scorer.letters(full, *ou)
            value['lmem'] = scorer.letters_of(mem)
            value['lmem+key'] = frame_scorer.letters(mem, *key)
            value['lmem+online_uniform'] = frame_scorer.letters(mem, *ou)
            for k in ('lrelook', 'lcontrol'):
                value[f'{k}_text'] = frame_scorer.letters(looked[k], *key)
                value[k] = frame_scorer.letters(looked[k], *look[k])
            value['lrelook_frames'] = frame_scorer.letters(mem, *look['lrelook'])
            mlook = None
            if v2:
                mlook = lm.memory_input(qonly, lm.render_memory(bounds, scenes, caps, plan_l['memory_targets']))
                value['mrelook_text'] = frame_scorer.letters(mlook, *key)
                value['mrelook'] = frame_scorer.letters(mlook, *img(frames_at(
                    pf, set(clip['keyframes']) | {t for v in plan_l['memory_seconds'].values() for t in v})))
            reuse_input = None
            if qi > 0:
                reuse_input = lm.memory_input(qonly, lm.render_memory(bounds, scenes, caps, looked_before))
                value[lm.REUSE_ARM] = frame_scorer.letters(reuse_input, *key)
            sync()
            if max(v['tokens'] for v in value.values() if isinstance(v, dict) and 'tokens' in v) > limit:
                raise ValueError('Capacity exceeded')
            looked_before |= set(plan_l['memory_targets'] if v2 else plan['targets'])   # write back after this question
            value.update(scoring_seconds=time.monotonic() - t0, complete=True, at=now(),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated())
            dest = folder / 'runs' / uid
            dest.mkdir(parents=True)
            write(dest / 'inputs.json', dict(lmem=mem, lrelook=looked['lrelook'], lcontrol=looked['lcontrol'],
                                             mrelook=mlook, reuse=reuse_input))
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
    v2 = read(out / 'experiment.json').get('settings', {}).get('variant') == 'v2'
    arms = lm.ARMS2 if v2 else lm.ARMS
    value = dict(updated_at=now(), version=lm.VERSION2 if v2 else lm.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: {a: results[u][a]['normalized'] for a in arms + ((lm.REUSE_ARM,) if lm.REUSE_ARM in results[u] else ())}
                  for u in ids}
        repeat = [u for u in ids if lm.REUSE_ARM in results[u]]
        value.update(lm.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], repeat, v2))
        w = {}
        for f in SOURCE.glob('shards/s*/runs/*/scores.json'):
            r = read(f); w[r['question_id']] = r
        value['agreement_with_scheme_w'] = {a: sum(rfs.fs.argmax(results[u][a]['normalized'])
                                                   == rfs.fs.argmax(w[u][a]['normalized']) for u in ids)
                                            for a in ('qonly', 'full', 'qonly+uniform16', 'full+uniform16',
                                                      'qonly+key', 'qonly+online_uniform')}
    if results:
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in arms}
        value['mean_scoring_seconds'] = sum(r['scoring_seconds'] for r in rs) / len(rs)
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    pp = sub.add_parser('prepare')
    pp.add_argument('--out', type=Path, required=True); pp.add_argument('--variant', choices=('v1', 'v2'), default='v1')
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
        print(json.dumps(prepare(out, a.variant), indent=1))
    elif a.cmd == 'work':
        work(out, a.shard, a.shards)
    elif a.cmd == 'supervise':
        clean.ENTRY = ENTRY
        clean.supervise(out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
