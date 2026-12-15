"""Scheme W-L6: option-contrast look-up with rare-word weighting (method in script_core/scene_memory_contrast.py).

  prepare   CPU. Clips/cases copied from the finished W-L5 r2 run (hash-checked). The reader's top-2 options
            come from the archived W-L2 lmem+key scores (W-L5 reproduced them exactly; no labels); option-contrast
            and weighting-only (W-L5 phrase) look-ups are computed here and frozen.
  supervise --shard i --shards n --gpu 0123   (shared-GPU admission, waits for memory, no automatic retry)
  report    CPU. Gold labels are read only here.
Per question: one greedy generation (contrast phrase), then reader scoring.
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
from script.run_scene_memory_look import TextGenerator
from script_core import scene_memory_lavila as lm
from script_core import scene_memory_look as lk
from script_core import scene_memory_contrast as ct
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_scene_memory_contrast.py'
SOURCE = clean.WORK / 'WL5-lavila-caption-grounded-frames-500-20261127-r2'
WL2 = clean.WORK / 'WL2-lavila-scene-memory-all-objects-500-20261127-r1'


def scores_of(root):
    out = {}
    for f in root.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        out[r['question_id']] = r
    return out


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    for src in (SOURCE, WL2):
        if not read(src / 'report.json').get('complete'):
            raise ValueError(f'{src.name} is not complete')
    clean.verify(SOURCE)
    began = time.monotonic()
    ids = read(SOURCE / 'cohort.json')
    order = read(SOURCE / 'clip_order.json')
    wl2, wl5 = scores_of(WL2), scores_of(SOURCE)
    if any(wl2[u]['lmem+key']['normalized'] != wl5[u]['lmem+key']['normalized'] for u in ids):
        raise ValueError('W-L5 lmem+key does not reproduce W-L2')
    out.mkdir(parents=True)
    shutil.copytree(SOURCE / 'clips', out / 'clips')
    stats = dict(opt_found=0, opt_both_sides=0, opt_no_contrast_words=0, idf_found=0, opt_seconds=0,
                 idf_seconds=0, idf_dropped_all_words=0, idf_same_as_wl5=0)
    for i in range(len(order)):
        clip = read(out / 'clips' / f'{i:03d}.json')
        caps = {int(k): v for k, v in clip['captions'].items()}
        keys = set(clip['keyframes'])
        for u in clip['questions']:
            shutil.copytree(SOURCE / 'cases' / u, out / 'cases' / u)
            q = read(out / 'cases' / u / 'question.json')
            op = ct.option_plan(u, q['question'], q['options'], wl2[u]['lmem+key']['normalized'], caps, keys)
            ip = ct.phrase_plan(u, wl5[u]['generation']['phrase'], caps, keys)
            write(out / 'cases' / u / 'plan_c.json', dict(option=op, idf=ip, wl5_phrase=wl5[u]['generation']['phrase']))
            stats['opt_found'] += bool(op['found']); stats['opt_seconds'] += len(op['found'])
            stats['opt_both_sides'] += all(op['seconds'])
            stats['opt_no_contrast_words'] += not any(op['used_words'])
            stats['idf_found'] += bool(ip['found']); stats['idf_seconds'] += len(ip['found'])
            stats['idf_dropped_all_words'] += bool(ip['words']) and not ip['used_words']
            stats['idf_same_as_wl5'] += ip['look'] == wl5[u]['plan']['look']
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json', 'clip_order.json'):
        shutil.copyfile(SOURCE / name, out / name)
    src_hashes = read(SOURCE / 'frozen_hashes.json')
    checked = 0
    for x in out.rglob('*'):
        if x.is_file():
            rel = str(x.relative_to(out))
            if rel in src_hashes:
                if sha(x) != src_hashes[rel]:
                    raise ValueError('Copied file differs from W-L5: ' + rel)
                checked += 1
    write(out / 'experiment.json', dict(
        version=ct.VERSION, scheme='W-L6', created_at=now(), entry=ENTRY, planned=len(ids), arms=list(ct.ARMS),
        anchors=dict(wl2=list(ct.SHARED_WL2), wl5=list(ct.SHARED_WL5)), source=str(SOURCE),
        copied_files_hash_checked=checked, prepare_stats=stats,
        settings=dict(n_look=ct.N_LOOK, per_option=ct.PER_OPTION, max_df=ct.MAX_DF, min_gap=lk.MIN_GAP,
                      max_new_tokens=lk.MAX_NEW, grid=list(ct.GRID), frame_height=252,
                      contrast_prompt=ct.CONTRAST_PROMPT),
        notes=['top-2 options = argmax order of the reader under coarse memory + keyframes (W-L2 archived scores, '
               'reproduced exactly by W-L5); question-time information, no labels',
               'options are used only to decide where to look; the reader receives captions and frames, not '
               'option-derived text',
               'rare-word weight log(N/df) per clip; words in > 20% of caption seconds ignored',
               'opt_look: words of one top option not in the other nor the question; 4 best seconds per option',
               'gen_look: model (question + two top options + coarse memory, no frames) names one visible thing '
               'telling them apart; idf_look: W-L5 look-for phrase with the weighting',
               'nothing found: no captions, 8 uniform frames; controls: opt captions + same number of frames at '
               'random / uniform seconds'],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300 and all 500 also reported)',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'many comparisons; no multiple-comparison correction'],
        resource=dict(admission_mib=base.ADMISSION_MIB, physical_pool_mib=base.POOL_MIB),
        failure_policy='No automatic retry. Errors stop the worker and are kept.',
        prepare_seconds_cpu=round(time.monotonic() - began, 1)))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), copied_files_hash_checked=checked, **stats)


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
    model, processor = backend.load('vlm')
    frame_scorer = probe.FrameScorer(scorer, processor)
    probe.frame_gate(gate, scorer, frame_scorer)
    limit = int(cfg['models']['max_input_tokens'])
    generate = TextGenerator(model, processor, torch)
    clip0 = read(out / 'clips' / '000.json')
    u0 = clip0['questions'][0]
    q0 = read(out / 'cases' / u0 / 'question.json')
    a0, b0 = read(out / 'cases' / u0 / 'plan_c.json')['option']['top2']
    p0 = ct.contrast_prompt(q0['question'], clip0['memory_text'], q0['options'][a0], q0['options'][b0])
    g1, g2 = generate(p0, limit), generate(p0, limit)
    gen_gate = dict(first=g1, second=g2, passed=bool(g1['phrase']) and g1['finished'] and g1['raw'] == g2['raw'])
    write(gate / 'generation_gate.json', gen_gate)
    if not gen_gate['passed']:
        raise RuntimeError('Generation gate failed')
    order = read(out / 'clip_order.json')
    mine = list(range(len(order)))[shard::shards]
    planned = sum(len(read(out / 'clips' / f'{i:03d}.json')['questions']) for i in mine)
    done = 0
    for i in mine:
        clip = read(out / 'clips' / f'{i:03d}.json')
        caps = {int(k): v for k, v in clip['captions'].items()}
        keys = set(clip['keyframes'])
        memory_text = clip['memory_text']
        for qi, uid in enumerate(clip['questions']):
            write(folder / 'progress.json', dict(at=now(), state='running', clip=clip['clip'], question_id=uid,
                  completed=done, planned=planned, stage_started_unix=time.time(), hard_allowance_seconds=900,
                  pid=os.getpid()))
            case = out / 'cases' / uid
            q = read(case / 'question.json')
            qonly = read(case / 'arms' / 'question_only.json')['final_input']
            pf = read(case / 'plan_wl.json')['frames']
            pc = read(case / 'plan_c.json')
            op, ip = pc['option'], pc['idf']
            a, b = op['top2']
            sync(); t0 = time.monotonic()
            gen = generate(ct.contrast_prompt(q['question'], memory_text, q['options'][a], q['options'][b]), limit)
            sync(); gen_s = time.monotonic() - t0
            gp = ct.phrase_plan(uid, gen['phrase'], caps, keys)
            mem = lm.memory_input(qonly, memory_text)
            text = lambda plan: lm.memory_input(qonly, memory_text + ct.looked_block(plan['found'], caps))
            key_frames = frames_at(pf, keys)

            def img(extra):
                frames = sorted(key_frames + rfs.frame_list(uid, sorted(extra)), key=lambda f: f['time'])
                return frames, frame_scorer.images(frames)
            t1 = time.monotonic()
            value = dict(question_id=uid, clip=clip['clip'], question_index_in_clip=qi, generation=gen,
                         gen_plan=gp, generation_seconds=gen_s)
            value['lmem+key'] = frame_scorer.letters(mem, *(key_frames, frame_scorer.images(key_frames)))
            ot = text(op)
            value['opt_look'] = frame_scorer.letters(ot, *img(op['look']))
            value['opt_random'] = frame_scorer.letters(ot, *img(op['random']))
            value['opt_uniform'] = (dict(value['opt_look'], copied_from='opt_look') if op['look'] == op['uniform']
                                    else frame_scorer.letters(ot, *img(op['uniform'])))
            value['gen_look'] = frame_scorer.letters(text(gp), *img(gp['look']))
            value['idf_look'] = frame_scorer.letters(text(ip), *img(ip['look']))
            sync()
            if max(v['tokens'] for v in value.values() if isinstance(v, dict) and 'tokens' in v) > limit:
                raise ValueError('Capacity exceeded')
            value.update(scoring_seconds=time.monotonic() - t1, complete=True, at=now(),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated())
            dest = folder / 'runs' / uid
            dest.mkdir(parents=True)
            write(dest / 'inputs.json', dict(contrast_prompt=ct.contrast_prompt(q['question'], memory_text,
                                                                                 q['options'][a], q['options'][b]),
                                             opt_text=ot, gen_text=text(gp), idf_text=text(ip)))
            write(dest / 'scores.json', value)
            done += 1
            print(json.dumps(dict(shard=shard, completed=done, id=uid, opt=op['rule'], gen=gen['phrase'],
                                  gen_rule=gp['rule'], score_s=round(value['scoring_seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=done, planned=planned, pid=os.getpid()))


def report(out):
    results = scores_of(out)
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=ct.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        wl2, wl5 = scores_of(WL2), scores_of(SOURCE)
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: dict({a: results[u][a]['normalized'] for a in ct.ARMS},
                          **{a: wl2[u][a]['normalized'] for a in ct.SHARED_WL2},
                          **{a: wl5[u][a]['normalized'] for a in ct.SHARED_WL5}) for u in ids}
        plans = {u: read(out / 'cases' / u / 'plan_c.json') for u in ids}
        opt_found = [u for u in ids if plans[u]['option']['found']]
        subsets = dict(opt_found=opt_found, opt_not_found=[u for u in ids if not plans[u]['option']['found']],
                       gen_found=[u for u in ids if results[u]['gen_plan']['found']],
                       lmem_key_margin_lt_03=[u for u in ids if lk.margin(scores[u]['lmem+key']) < .3])
        value.update(ct.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], subsets))
        value['agreement_with_wl2_lmem_key'] = sum(
            lm.argmax(results[u]['lmem+key']['normalized']) == lm.argmax(wl2[u]['lmem+key']['normalized']) for u in ids)
        value['prepare_stats'] = read(out / 'experiment.json')['prepare_stats']
        value['gen_stats'] = dict(found=len(subsets['gen_found']),
                                  empty_phrase=sum(not results[u]['generation']['phrase'] for u in ids),
                                  unfinished=sum(not results[u]['generation']['finished'] for u in ids))
    if results:
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in ct.ARMS}
        value['mean_generation_seconds'] = sum(r['generation_seconds'] for r in rs) / len(rs)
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
