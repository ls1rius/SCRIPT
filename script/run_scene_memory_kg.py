"""Scheme W-L4: six knowledge-graph variants on the W-L2/W-L3 scene memory (method in script_core/scene_memory_kg.py).

  prepare   CPU. Clips, captions, memories, keyframes and the W-L2 word look-up are copied from the prepared
            W-L3 run; every variant memory and retrieval is computed here and frozen; NLTK WordNet is read
            from a private copy (sha256 recorded).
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
from collections import Counter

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
from script_core import scene_memory_kg as kg
import numpy as np
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_scene_memory_kg.py'
SOURCE = clean.WORK / 'WL3-lavila-temporal-quadruples-500-20261127-r1'
WL2 = clean.WORK / 'WL2-lavila-scene-memory-all-objects-500-20261127-r1'
NLTK_DATA = clean.WORK / 'nltk-data-wordnet-20261127'
TEXT_FEATURES = clean.WORK / 'lavila-text-features-eva8b-20261126'
CATEGORIES = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema/categories.json')
SHARED = ('qonly+key', 'full+key', 'lmem', 'lmem+key', 'mrelook_text')


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    if read(SOURCE / 'experiment.json')['version'] != tk.VERSION:
        raise ValueError('source is not a W-L3 run')
    for rel, expected in read(SOURCE / 'frozen_hashes.json').items():
        if rel.startswith(('clips/', 'cases/')) and sha(SOURCE / rel) != expected:
            raise ValueError('W-L3 prepared file changed: ' + rel)
    import torch
    os.environ['NLTK_DATA'] = str(NLTK_DATA)
    nltk_sha = {p.name: sha(p) for p in sorted((NLTK_DATA / 'corpora').glob('*.zip'))}
    began = time.monotonic()
    ids = read(SOURCE / 'cohort.json')
    order = read(SOURCE / 'clip_order.json')
    out.mkdir(parents=True)
    (out / 'clips').mkdir()
    stats = dict(activities=[], scenes=0, dropped_seconds=0, seconds=0, vmem_empty_scenes=0,
                 type_rule=Counter(), type_typed_used=0, ppr_rule=Counter(), type_same=0, ppr_same=0,
                 feature_files={})
    for i, _ in enumerate(order):
        clip = read(SOURCE / 'clips' / f'{i:03d}.json')
        bounds = [tuple(b) for b in clip['bounds']]
        caps = {int(k): v for k, v in clip['captions'].items()}
        scenes, tscenes = clip['lavila_memory'], clip['temporal_memory']
        first = clip['questions'][0]
        ff, tf = rfs.FEATURES / f'{first}.pt', TEXT_FEATURES / f'{first}.npy'
        stats['feature_files'][first] = dict(image=sha(ff), text=sha(tf))
        image = torch.load(ff, map_location='cpu', weights_only=True).float().numpy()
        vcaps, dropped = kg.verified_captions(caps, image, np.load(tf))
        vscenes = lm.build_memory_v2(vcaps, bounds)
        closures = [kg.type_closure(v) for v in kg.scene_vocab(caps, bounds)]
        groups = kg.activities(scenes)
        stats['activities'].append(len(groups)); stats['scenes'] += len(bounds)
        stats['dropped_seconds'] += len(dropped); stats['seconds'] += len(caps)
        stats['vmem_empty_scenes'] += sum(not s['entities'] and not s['relations'] for s in vscenes)
        texts = dict(etl=kg.render_entity_timeline(bounds, tscenes),
                     hier=kg.render_hierarchy(bounds, scenes, caps),
                     evg=lm.render_memory(bounds, scenes, caps) + '\n' + kg.render_changes(bounds, scenes),
                     vmem=lm.render_memory(bounds, vscenes, caps))
        write(out / 'clips' / f'{i:03d}.json', dict(clip, kg_texts=texts, verified_memory=vscenes,
                                                    verified_dropped_seconds=dropped, activities=groups))
        for u in clip['questions']:
            shutil.copytree(SOURCE / 'cases' / u, out / 'cases' / u)
            case = out / 'cases' / u
            q = read(case / 'question.json')['question']
            word = read(case / 'plan_wl.json')['memory_targets']
            ty, tyi = kg.type_targets(q, caps, bounds, word, closures)
            pp, ppi = kg.ppr_targets(q, caps, bounds, word)
            write(case / 'plan_kg.json', dict(word_targets=word, type_targets=ty, type_info=tyi,
                                              ppr_targets=pp, ppr_info=ppi))
            stats['type_rule'][tyi['rule']] += 1; stats['ppr_rule'][ppi['rule']] += 1
            stats['type_typed_used'] += bool(tyi.get('typed_used'))
            stats['type_same'] += ty == sorted(word); stats['ppr_same'] += pp == sorted(word)
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json', 'clip_order.json',
                 'subsets.json'):
        shutil.copyfile(SOURCE / name, out / name)
    sub = read(out / 'subsets.json')
    plans = {u: read(out / 'cases' / u / 'plan_kg.json') for u in ids}
    sub['type_changed'] = [u for u in ids if plans[u]['type_targets'] != sorted(plans[u]['word_targets'])]
    sub['ppr_changed'] = [u for u in ids if plans[u]['ppr_targets'] != sorted(plans[u]['word_targets'])]
    write(out / 'subsets.json', sub)
    feature_files = stats.pop('feature_files')
    summary = dict(clips=len(order), scenes=stats['scenes'],
                   mean_activities_per_clip=round(sum(stats['activities']) / len(order), 2),
                   verified_dropped_seconds=stats['dropped_seconds'], seconds=stats['seconds'],
                   verified_empty_scenes=stats['vmem_empty_scenes'],
                   type_rule=dict(stats['type_rule']), type_typed_used=stats['type_typed_used'],
                   type_targets_same_as_word_lookup=stats['type_same'], ppr_rule=dict(stats['ppr_rule']),
                   ppr_targets_same_as_word_lookup=stats['ppr_same'],
                   subset_sizes={k: len(v) for k, v in sub.items()},
                   prepare_seconds_cpu=round(time.monotonic() - began, 1))
    write(out / 'feature_hashes.json', feature_files)
    write(out / 'experiment.json', dict(
        version=kg.VERSION, scheme='W-L4', created_at=now(), entry=ENTRY, planned=len(ids), arms=list(kg.ARMS),
        source=str(SOURCE), nltk_data=str(NLTK_DATA), nltk_sha256=nltk_sha, text_features=str(TEXT_FEATURES),
        image_features=str(rfs.FEATURES),
        settings=dict(type_depth=kg.TYPE_DEPTH, type_min_depth=kg.TYPE_MIN_DEPTH, type_weight=kg.TYPE_WEIGHT,
                      activity_jaccard=kg.ACTIVITY_JACCARD, ppr_damping=kg.PPR_DAMPING,
                      ppr_iterations=kg.PPR_ITERATIONS, verify_drop=kg.VERIFY_DROP,
                      etl_entities=kg.ETL_ENTITIES, etl_occurrences=kg.ETL_OCCURRENCES, frame_height=252),
        notes=['all arms use the scene keyframes only (or no frames); look-up arms attach caption lines of 2 scenes '
               'to the W-L2 memory; retrieval falls back to the W-L2 look-up without a hit (score copied when '
               'the input is identical)',
               'pre-scoring CPU checks: WordNet type layer raises own-clip word coverage 11.5% -> 43.0% but a '
               'mismatched-clip control rises 3.8% -> 37.6% (mostly generic matches); image-text similarity '
               'lowest quarter 32.7% vs highest 50.9% narration confirmation',
               'settings fixed before scoring; activity threshold, PPR damping and the 25% drop not tuned on QA'],
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in kg.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05; the honest baseline is '
                  'qonly+key (lmem+key is low on Rest-200 in W-L2: 130 vs 138)',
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
    order = read(out / 'clip_order.json')
    mine = list(range(len(order)))[shard::shards]
    planned = sum(len(read(out / 'clips' / f'{i:03d}.json')['questions']) for i in mine)
    done = 0
    for i in mine:
        clip = read(out / 'clips' / f'{i:03d}.json')
        bounds = [tuple(b) for b in clip['bounds']]
        caps = {int(k): v for k, v in clip['captions'].items()}
        scenes, texts = clip['lavila_memory'], clip['kg_texts']
        for qi, uid in enumerate(clip['questions']):
            write(folder / 'progress.json', dict(at=now(), state='running', clip=clip['clip'], question_id=uid,
                  completed=done, planned=planned, stage_started_unix=time.time(), hard_allowance_seconds=900,
                  pid=os.getpid()))
            case = out / 'cases' / uid
            plan = read(case / 'plan_kg.json')
            qonly = read(case / 'arms' / 'question_only.json')['final_input']
            full = read(case / 'arms' / 'full180_time.json')['final_input']
            look = lambda t: lm.memory_input(qonly, lm.render_memory(bounds, scenes, caps, t))
            inp = dict(lmem=look(()), mrelook=look(plan['word_targets']), tyrelook=look(plan['type_targets']),
                       pprelook=look(plan['ppr_targets']),
                       **{k: lm.memory_input(qonly, v) for k, v in texts.items()})
            sync(); t0 = time.monotonic()
            frames = frames_at(read(case / 'plan_wl.json')['frames'], clip['keyframes'])
            key = (frames, frame_scorer.images(frames))
            value = dict(question_id=uid, clip=clip['clip'], question_index_in_clip=qi)
            value['qonly+key'] = frame_scorer.letters(qonly, *key)
            value['full+key'] = frame_scorer.letters(full, *key)
            value['lmem'] = scorer.letters_of(inp['lmem'])
            value['lmem+key'] = frame_scorer.letters(inp['lmem'], *key)
            value['mrelook_text'] = frame_scorer.letters(inp['mrelook'], *key)
            copied = {}
            for arm, k in (('tyrelook_text', 'tyrelook'), ('pprelook_text', 'pprelook')):
                copied[arm] = inp[k] == inp['mrelook']
                value[arm] = value['mrelook_text'] if copied[arm] else frame_scorer.letters(inp[k], *key)
            value['etl'] = scorer.letters_of(inp['etl'])
            value['etl+key'] = frame_scorer.letters(inp['etl'], *key)
            value['hier+key'] = frame_scorer.letters(inp['hier'], *key)
            value['vmem'] = scorer.letters_of(inp['vmem'])
            value['vmem+key'] = frame_scorer.letters(inp['vmem'], *key)
            value['evg+key'] = frame_scorer.letters(inp['evg'], *key)
            sync()
            if max(v['tokens'] for v in value.values() if isinstance(v, dict) and 'tokens' in v) > limit:
                raise ValueError('Capacity exceeded')
            value.update(copied_from_mrelook=copied, scoring_seconds=time.monotonic() - t0, complete=True,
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
    value = dict(updated_at=now(), version=kg.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: {a: results[u][a]['normalized'] for a in kg.ARMS} for u in ids}
        value.update(kg.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], read(out / 'subsets.json')))
        w = {}
        for f in list(WL2.glob('shards/s*/runs/*/scores.json')):
            r = read(f); w[r['question_id']] = r
        both = [u for u in ids if u in w]
        value['agreement_with_wl2_anchor'] = dict(questions=len(both), **{
            a: sum(rfs.fs.argmax(results[u][a]['normalized']) == rfs.fs.argmax(w[u][a]['normalized']) for u in both)
            for a in SHARED})
    if results:
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in kg.ARMS}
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
