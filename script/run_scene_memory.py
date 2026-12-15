"""Scheme W: online scene memory + targeted re-look (method in script_core/scene_memory.py).

  prepare   CPU. Online segmentation (TAU from Dev-300 features, no labels), keyframes, online uniform,
            memory / relook / control seconds; clips grouped (same Ego4D video + start -> one memory);
            inputs copied from scheme V; freeze.
  supervise --shard i --shards n --gpu 0123   (shared-GPU admission, waits for memory, no automatic retry)
  report    CPU. Gold labels are read only here.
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
from script_core import scene_memory as sm
from script_core import frame_seg as fg
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_scene_memory.py'
SOURCE = clean.WORK / 'V-scene-frames-500-20261127-r1'
UID_TO_EGO4D = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema/uid_to_ego4d.json')
BATCH = 6


def prepare(out):
    import numpy as np
    import torch
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(SOURCE / 'report.json').get('complete'):
        raise ValueError('scheme V is not complete')
    began = time.monotonic()
    ids, cohorts = read(SOURCE / 'cohort.json'), read(SOURCE / 'cohorts.json')
    ego = read(UID_TO_EGO4D)
    clips = {}
    for u in ids:
        clips.setdefault(f"{ego[u]['video_uid']}@{ego[u]['starting_sec']}", []).append(u)
    owner = {u: c for c, us in clips.items() for u in us}
    feats = {}
    for c, us in clips.items():
        f = rfs.FEATURES / f'{us[0]}.pt'
        feats[c] = (f, fg.normalize(torch.load(f, map_location='cpu', weights_only=True).float().numpy()))
    dev_clips = list(dict.fromkeys(owner[u] for u in cohorts['dev']))
    offline_k = {u: read(SOURCE / 'cases' / u / 'selection_v.json')['k'] for u in ids}
    tau = sm.choose_tau([feats[c][1] for c in dev_clips], [offline_k[clips[c][0]] for c in dev_clips])
    out.mkdir(parents=True)
    plans, f1, ks = {}, [], []
    for c, us in clips.items():
        x = feats[c][1]
        bounds = sm.online_segments(x, tau['tau'])
        keys = sm.keyframes(x, bounds)
        offline = [tuple(b) for b in read(SOURCE / 'cases' / us[0] / 'selection_v.json')['bounds_k']]
        f1.append(sm.boundary_f1(bounds, offline)); ks.append(len(bounds))
        plans[c] = dict(clip=c, questions=us, feature_file=str(feats[c][0]), feature_sha256=sha(feats[c][0]),
                        bounds=bounds, keyframes=keys, online_uniform=sm.online_uniform(),
                        memory_seconds=[sm.spread_in(a, b, sm.MEMORY_FRAMES) for a, b in bounds],
                        boundary_f1_vs_offline=f1[-1])
        (out / 'clips').mkdir(exist_ok=True)
        write(out / 'clips' / f'{len(plans) - 1:03d}.json', plans[c])
        plans[c]['file'] = f'clips/{len(plans) - 1:03d}.json'
    per_q = {}
    for u in ids:
        p = plans[owner[u]]
        src, case = SOURCE / 'cases' / u, out / 'cases' / u
        shutil.copytree(src, case, ignore=shutil.ignore_patterns('frames_*.json'))
        sel = read(case / 'selection_v.json')
        similarity = sel['similarity_q']
        bounds, keys = p['bounds'], p['keyframes']
        targets = sm.target_scenes(similarity, bounds)
        control = sm.control_scenes(u, bounds)
        rl, cl = sm.relook_seconds(bounds, targets, set(keys)), sm.relook_seconds(bounds, control, set(keys))
        frames = sorted(set(keys) | set(p['online_uniform']) | {t for v in rl.values() for t in v}
                        | {t for v in cl.values() for t in v} | {t for v in p['memory_seconds'] for t in v})
        # frames are identical across questions of one clip (checked); each question reads its own folder
        write(case / 'plan_w.json', dict(clip=owner[u], clip_file=p['file'], targets=targets, control=control,
                                         relook_seconds={str(k): v for k, v in rl.items()},
                                         control_seconds={str(k): v for k, v in cl.items()},
                                         frames=rfs.frame_list(u, frames)))
        per_q[u] = dict(targets=targets, control=control, overlap=len(set(targets) & set(control)))
    for c, us in clips.items():
        for u in us[1:]:
            for t in (0, 60, 120, 179):
                if sha(probe.FRAMES / u / f'{t}.jpg') != sha(probe.FRAMES / us[0] / f'{t}.jpg'):
                    raise ValueError('Frames differ inside clip ' + c)
    order = list(clips)
    write(out / 'clip_order.json', order)
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(SOURCE / name, out / name)
    summary = dict(
        tau=tau, clips=len(clips), clips_with_repeat_questions=sum(len(v) > 1 for v in clips.values()),
        repeat_questions=sum(len(v) - 1 for v in clips.values()),
        scenes=dict(mean=round(float(np.mean(ks)), 2), p10=float(np.percentile(ks, 10)),
                    median=float(np.median(ks)), p90=float(np.percentile(ks, 90)), min=min(ks), max=max(ks)),
        boundary_f1_vs_offline_mean=round(float(np.mean(f1)), 3),
        online_uniform_frames=len(sm.online_uniform()),
        target_control_overlap_mean=round(float(np.mean([v['overlap'] for v in per_q.values()])), 3),
        prepare_seconds_cpu=round(time.monotonic() - began, 1))
    write(out / 'experiment.json', dict(
        version=sm.VERSION, scheme='W', created_at=now(), entry=ENTRY, planned=len(ids), arms=list(sm.ARMS),
        reuse_arm=sm.REUSE_ARM, source=str(SOURCE),
        prompts=dict(memory=sm.MEMORY_PROMPT, observe=sm.OBSERVE_PROMPT),
        settings=dict(min_len=sm.MIN_LEN, max_len=sm.MAX_LEN, uniform_cap=sm.UNIFORM_CAP,
                      memory_frames=sm.MEMORY_FRAMES, relook_frames=sm.RELOOK_FRAMES, targets=sm.TARGETS,
                      memory_max_tokens=sm.MEMORY_MAX_TOKENS, observe_max_tokens=sm.OBSERVE_MAX_TOKENS,
                      batch=BATCH, frame_height=252, decoding='greedy'),
        notes=['memory is built once per clip (same Ego4D video and start); segmentation uses the clip\'s first '
               'question features; frames are byte-identical inside a clip',
               'memory, segmentation and keyframes never see the question; relook sees the question text only '
               '(no options); the reader sees question + options as always',
               'targets use the archived question-only CLIP similarity; control scenes are random (seeded)',
               'reuse: questions after the first on a clip read the memory with earlier write-backs'],
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in sm.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300, all 500 also reported); '
                  'selective relook threshold on reader margin chosen on Dev-300',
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


# ---------------------------------------------------------------- GPU worker

class Generator:
    def __init__(self, model, processor, torch, frame_scorer):
        self.model, self.processor, self.torch, self.fs = model, processor, torch, frame_scorer
        self.pad = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')

    def batch(self, items, max_new):
        """items: [(frames, prompt)] -> [dict(text, input_tokens, output_tokens, finished)]."""
        tok = self.processor.tokenizer
        side, tok.padding_side = tok.padding_side, 'left'
        try:
            texts, images = [], []
            for frames, prompt in items:
                content = []
                for f in frames:
                    content += [{'type': 'text', 'text': f"Frame at {f['time']}s:"}, {'type': 'image'}]
                content.append({'type': 'text', 'text': prompt})
                texts.append(self.processor.apply_chat_template([dict(role='user', content=content)],
                                                                tokenize=False, add_generation_prompt=True))
                images += self.fs.images(frames)
            enc = self.processor(text=texts, images=images, padding=True, return_tensors='pt')
            expected = sum(int(g.prod()) for g in enc.image_grid_thw) // 4
            if int((enc.input_ids == self.pad).sum()) != expected:
                raise ValueError('Image token count mismatch')
            enc = enc.to(self.model.device)
            with self.torch.inference_mode():
                gen = self.model.generate(**enc, do_sample=False, max_new_tokens=max_new)
        finally:
            tok.padding_side = side
        new = gen[:, enc.input_ids.shape[1]:]
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>')}
        out = []
        for i, row in enumerate(new.tolist()):
            out.append(dict(text=tok.decode(row, skip_special_tokens=True).strip(),
                            input_tokens=int(enc.attention_mask[i].sum()),
                            output_tokens=sum(1 for t in row if t != tok.pad_token_id),
                            finished=any(t in eos for t in row)))
        return out

    def many(self, items, max_new):
        out = []
        for i in range(0, len(items), BATCH):
            out += self.batch(items[i:i + BATCH], max_new)
        return out


def frames_at(plan_frames, seconds):
    by = {f['time']: f for f in plan_frames}
    return [by[t] for t in sorted(seconds)]


def my_clips(out, shard, shards):
    return read(out / 'clip_order.json')[shard::shards]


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
    gen = Generator(model, processor, torch, frame_scorer)
    limit = int(cfg['models']['max_input_tokens'])
    clips = my_clips(out, shard, shards)
    planned = sum(len(read(out / 'clips' / f'{read(out / "clip_order.json").index(c):03d}.json')['questions'])
                  for c in clips)
    done = 0
    order = read(out / 'clip_order.json')
    for ci, c in enumerate(clips):
        clip = read(out / 'clips' / f'{order.index(c):03d}.json')
        first = clip['questions'][0]
        write(folder / 'progress.json', dict(at=now(), state='running', clip=c, question_id=first, completed=done,
              planned=planned, stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
        plan0 = read(out / 'cases' / first / 'plan_w.json')
        bounds = [tuple(b) for b in clip['bounds']]
        sync(); t0 = time.monotonic()
        items = [(frames_at(plan0['frames'], secs), sm.MEMORY_PROMPT.format(a=a, b=b))
                 for secs, (a, b) in zip(clip['memory_seconds'], bounds)]
        raw = gen.many(items, sm.MEMORY_MAX_TOKENS)
        sync(); memory_seconds = time.monotonic() - t0
        scenes = [sm.parse_memory(r['text']) for r in raw]
        parsed = sum(s['parsed']['summary'] and s['parsed']['entities'] for s in scenes)
        if ci == 0:
            ok = parsed >= len(scenes) / 2 and all(r['text'] for r in raw)
            write(folder / 'memory_gate.json', dict(at=now(), passed=ok, parsed=parsed, scenes=len(scenes), raw=raw,
                                                    benchmark_accuracy_used=False))
            if not ok:
                raise RuntimeError('Memory gate failed on the first clip')
        cdir = folder / 'clips' / f'{order.index(c):03d}'
        cdir.mkdir(parents=True)
        write(cdir / 'memory.json', dict(clip=c, bounds=bounds, raw=raw, scenes=scenes, parsed_scenes=parsed,
                                         entity_scene_counts=sm.entity_stats(scenes), seconds=memory_seconds))
        added = {}
        for qi, uid in enumerate(clip['questions']):
            write(folder / 'progress.json', dict(at=now(), state='running', clip=c, question_id=uid, completed=done,
                  planned=planned, stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
            case = out / 'cases' / uid
            plan = read(case / 'plan_w.json')
            pf = plan['frames']
            qonly = read(case / 'arms' / 'question_only.json')['final_input']
            full = read(case / 'arms' / 'full180_time.json')['final_input']
            question = read(case / 'question.json')['question']
            uniform16 = read(case / 'frames.json')
            key = frames_at(pf, clip['keyframes'])
            ou = frames_at(pf, clip['online_uniform'])
            mem_text = sm.render_memory(bounds, scenes)
            mem = sm.memory_input(qonly, mem_text)
            sync(); t1 = time.monotonic()
            obs_items, obs_keys = [], []
            for kind, sc, secs in (('relook', plan['targets'], plan['relook_seconds']),
                                   ('control', plan['control'], plan['control_seconds'])):
                for i in sc:
                    a, b = bounds[i]
                    obs_items.append((frames_at(pf, secs[str(i)]), sm.OBSERVE_PROMPT.format(a=a, b=b, question=question)))
                    obs_keys.append((kind, i))
            obs_raw = gen.many(obs_items, sm.OBSERVE_MAX_TOKENS)
            sync(); observe_seconds = time.monotonic() - t1
            facts = {'relook': {}, 'control': {}}
            for (kind, i), r in zip(obs_keys, obs_raw):
                facts[kind][i] = sm.parse_observation(r['text'])

            def with_added(extra):
                merged = {k: list(v) for k, v in added.items()}
                for k, v in extra.items():
                    merged.setdefault(k, []).extend(v)
                return merged

            def updated(kind):
                fresh = {i: [f'{x}' for x in v] for i, v in facts[kind].items()}
                return sm.memory_input(qonly, sm.render_memory(bounds, scenes, fresh))

            look = {k: frames_at(pf, set(clip['keyframes']) | {t for v in plan[f'{k}_seconds'].values() for t in v})
                    for k in ('relook', 'control')}
            sync(); t2 = time.monotonic()
            value = dict(question_id=uid, clip=c, question_index_in_clip=qi)

            def img(frames):
                return frames, frame_scorer.images(frames)
            u16, keyi, oui = img(uniform16), img(key), img(ou)
            value['qonly'] = scorer.letters_of(qonly)
            value['full'] = scorer.letters_of(full)
            value['qonly+uniform16'] = frame_scorer.letters(qonly, *u16)
            value['full+uniform16'] = frame_scorer.letters(full, *u16)
            value['qonly+online_uniform'] = frame_scorer.letters(qonly, *oui)
            value['qonly+key'] = frame_scorer.letters(qonly, *keyi)
            value['mem'] = scorer.letters_of(mem)
            value['mem+key'] = frame_scorer.letters(mem, *keyi)
            value['mem+online_uniform'] = frame_scorer.letters(mem, *oui)
            for k in ('relook', 'control'):
                li = img(look[k])
                value[f'{k}_frames'] = frame_scorer.letters(mem, *li)
                value[k] = frame_scorer.letters(updated(k), *li)
            reuse_input = None
            if qi > 0:
                reuse_input = sm.memory_input(qonly, sm.render_memory(bounds, scenes, added))
                value[sm.REUSE_ARM] = frame_scorer.letters(reuse_input, *keyi)
            sync()
            if max(v['tokens'] for v in value.values() if isinstance(v, dict) and 'tokens' in v) > limit:
                raise ValueError('Capacity exceeded')
            for i, v in facts['relook'].items():           # write back after this question
                added.setdefault(i, []).extend(v)
            value.update(memory_seconds_clip=memory_seconds if qi == 0 else 0.0, observe_seconds=observe_seconds,
                         scoring_seconds=time.monotonic() - t2, complete=True, at=now(),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated())
            dest = folder / 'runs' / uid
            dest.mkdir(parents=True)
            write(dest / 'relook.json', dict(items=[dict(kind=k, scene=i, seconds=[f['time'] for f in it[0]], raw=r)
                                                    for (k, i), it, r in zip(obs_keys, obs_items, obs_raw)],
                                             facts={k: {str(i): v for i, v in d.items()} for k, d in facts.items()}))
            write(dest / 'inputs.json', dict(mem=mem, relook=updated('relook'), control=updated('control'),
                                             reuse=reuse_input))
            write(dest / 'scores.json', value)
            done += 1
            print(json.dumps(dict(shard=shard, completed=done, id=uid, mem_s=round(memory_seconds, 1),
                                  obs_s=round(observe_seconds, 1), score_s=round(value['scoring_seconds'], 1))),
                  flush=True)
        write(cdir / 'writebacks.json', {str(k): v for k, v in added.items()})
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=done, planned=planned, pid=os.getpid()))


def report(out):
    results = {}
    for f in out.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        if r['question_id'] in results:
            raise ValueError('Question done twice')
        results[r['question_id']] = r
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=sm.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: {a: results[u][a]['normalized'] for a in sm.ARMS + ((sm.REUSE_ARM,) if sm.REUSE_ARM in results[u] else ())}
                  for u in ids}
        repeat = [u for u in ids if sm.REUSE_ARM in results[u]]
        value.update(sm.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], repeat))
        agree = sum(rfs.fs.argmax(results[u]['qonly+uniform16']['normalized'])
                    == rfs.fs.argmax(read(next(rfs.FRAME_CLEAN.glob(f'shards/s*/runs/{u}/scores.json')))['qonly+F']['normalized'])
                    for u in ids)
        value['qonly_uniform16_agreement_with_frame_clean'] = agree
    if results:
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in sm.ARMS}
        value['mean_seconds'] = {k: sum(r[k] for r in rs) / len(rs)
                                 for k in ('observe_seconds', 'scoring_seconds')}
        mems = [read(f) for f in out.glob('shards/s*/clips/*/memory.json')]
        value['memory'] = dict(clips=len(mems), seconds_per_clip=sum(m['seconds'] for m in mems) / max(len(mems), 1),
                               scenes=sum(len(m['scenes']) for m in mems),
                               parsed_scenes=sum(m['parsed_scenes'] for m in mems),
                               mean_entities_per_scene=sum(len(s['entities']) for m in mems for s in m['scenes'])
                               / max(sum(len(m['scenes']) for m in mems), 1),
                               mean_relations_per_scene=sum(len(s['relations']) for m in mems for s in m['scenes'])
                               / max(sum(len(m['scenes']) for m in mems), 1))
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
