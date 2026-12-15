"""Scheme W-L5: confidence-triggered caption-grounded frame look-up (method in script_core/scene_memory_look.py).

  prepare   CPU. Clips (scenes, keyframes, LaViLa captions, W-L2 coarse memory) and cases are copied from the
            finished W-L2 run (hash-checked); freeze.
  supervise --shard i --shards n --gpu 0123   (shared-GPU admission, waits for memory, no automatic retry)
  report    CPU. Gold labels are read only here. Anchor arms are read from the W-L2 scores.
Per question: one greedy text generation (look-for phrase, question without options + coarse memory), then
reader scoring of the look-up arms.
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
from script_core import scene_memory_look as lk
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_scene_memory_look.py'
SOURCE = clean.WORK / 'WL2-lavila-scene-memory-all-objects-500-20261127-r1'


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(SOURCE / 'report.json').get('complete'):
        raise ValueError('W-L2 is not complete')
    clean.verify(SOURCE)
    began = time.monotonic()
    ids = read(SOURCE / 'cohort.json')
    order = read(SOURCE / 'clip_order.json')
    out.mkdir(parents=True)
    shutil.copytree(SOURCE / 'clips', out / 'clips')
    for i in range(len(order)):
        clip = read(out / 'clips' / f'{i:03d}.json')
        bounds = [tuple(b) for b in clip['bounds']]
        caps = {int(k): v for k, v in clip['captions'].items()}
        if lm.render_memory(bounds, clip['lavila_memory'], caps) != clip['memory_text']:
            raise ValueError('W-L2 memory text does not reproduce')
        for u in clip['questions']:
            shutil.copytree(SOURCE / 'cases' / u, out / 'cases' / u)
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json', 'clip_order.json'):
        shutil.copyfile(SOURCE / name, out / name)
    src_hashes = read(SOURCE / 'frozen_hashes.json')
    checked = 0
    for x in out.rglob('*'):
        if x.is_file():
            rel = str(x.relative_to(out))
            if rel in src_hashes:
                if sha(x) != src_hashes[rel]:
                    raise ValueError('Copied file differs from W-L2: ' + rel)
                checked += 1
    write(out / 'experiment.json', dict(
        version=lk.VERSION, scheme='W-L5', created_at=now(), entry=ENTRY, planned=len(ids), arms=list(lk.ARMS),
        anchors_from_wl2=list(lk.SHARED), source=str(SOURCE), copied_files_hash_checked=checked,
        settings=dict(n_look=lk.N_LOOK, min_gap=lk.MIN_GAP, max_new_tokens=lk.MAX_NEW, grid=list(lk.GRID),
                      frame_height=252, look_prompt=lk.LOOK_PROMPT),
        notes=['memory/scenes/keyframes/captions are W-L2 (coarse memory from LaViLa captions, no model text)',
               'look-for phrase: greedy generation, question WITHOUT options + coarse memory text, no frames',
               'phrase words searched in every second\'s raw LaViLa caption (keyframe seconds skipped); best seconds '
               '(most phrase words, earliest on ties, >=2 s apart), up to 8',
               'found: caption lines attached + frames at those seconds (look); look_text = captions only; '
               'look_frames_only = frames only; look_random / look_uniform = same captions, same number of frames '
               'at random (seeded by question id) / uniform non-keyframe seconds',
               'not found: no captions attached, 8 uniform frames (look == look_uniform == look_frames_only; '
               'look_text == lmem+key and its score is copied)',
               'selective: look-up only when the lmem+key top-2 margin < threshold (chosen on Dev-300); controls '
               'also reported at the same threshold'],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300 and all 500 also reported)',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'many comparisons; no multiple-comparison correction',
                  'trigger is reader margin, not a model sufficiency judgement'],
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
    return dict(questions=len(ids), clips=len(order), copied_files_hash_checked=checked)


class TextGenerator:
    def __init__(self, model, processor, torch):
        self.model, self.processor, self.torch = model, processor, torch

    def __call__(self, prompt, limit):
        tok = self.processor.tokenizer
        text = self.processor.apply_chat_template([dict(role='user', content=[{'type': 'text', 'text': prompt}])],
                                                  tokenize=False, add_generation_prompt=True)
        enc = self.processor(text=[text], return_tensors='pt')
        if enc.input_ids.shape[1] > limit:
            raise ValueError('Generation input exceeds configured capacity; no truncation')
        enc = enc.to(self.model.device)
        with self.torch.inference_mode():
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=lk.MAX_NEW)
        row = gen[0, enc.input_ids.shape[1]:].tolist()
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>')}
        raw = tok.decode(row, skip_special_tokens=True)
        return dict(raw=raw, phrase=lk.clean_phrase(raw), input_tokens=int(enc.input_ids.shape[1]),
                    output_tokens=len(row), finished=any(t in eos for t in row))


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
    # generation gate: non-empty, finished, repeatable (no accuracy used)
    clip0 = read(out / 'clips' / '000.json')
    q0 = read(out / 'cases' / clip0['questions'][0] / 'question.json')['question']
    p0 = lk.look_prompt(q0, clip0['memory_text'])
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
            question = read(case / 'question.json')['question']
            qonly = read(case / 'arms' / 'question_only.json')['final_input']
            pf = read(case / 'plan_wl.json')['frames']
            sync(); t0 = time.monotonic()
            gen = generate(lk.look_prompt(question, memory_text), limit)
            sync(); gen_s = time.monotonic() - t0
            p = lk.plan(uid, gen['phrase'], caps, keys)
            mem = lm.memory_input(qonly, memory_text)
            text = lm.memory_input(qonly, memory_text + lk.found_block(gen['phrase'], p['found'], caps))
            key_frames = frames_at(pf, keys)

            def img(extra):
                frames = sorted(key_frames + rfs.frame_list(uid, sorted(extra)), key=lambda f: f['time'])
                return frames, frame_scorer.images(frames)
            t1 = time.monotonic()
            key = (key_frames, frame_scorer.images(key_frames))
            look_f, rand_f, unif_f = img(p['look']), img(p['random']), img(p['uniform'])
            value = dict(question_id=uid, clip=clip['clip'], question_index_in_clip=qi, generation=gen, plan=p,
                         generation_seconds=gen_s)
            value['lmem+key'] = frame_scorer.letters(mem, *key)
            value['look_text'] = (dict(value['lmem+key'], copied_from='lmem+key') if not p['found']
                                  else frame_scorer.letters(text, *key))
            value['look'] = frame_scorer.letters(text, *look_f)
            value['look_frames_only'] = (dict(value['look'], copied_from='look') if not p['found']
                                         else frame_scorer.letters(mem, *look_f))
            value['look_random'] = frame_scorer.letters(text, *rand_f)
            value['look_uniform'] = (dict(value['look'], copied_from='look') if p['look'] == p['uniform']
                                     else frame_scorer.letters(text, *unif_f))
            sync()
            if max(v['tokens'] for v in value.values() if isinstance(v, dict) and 'tokens' in v) > limit:
                raise ValueError('Capacity exceeded')
            value.update(scoring_seconds=time.monotonic() - t1, complete=True, at=now(),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated())
            dest = folder / 'runs' / uid
            dest.mkdir(parents=True)
            write(dest / 'inputs.json', dict(look_prompt=lk.look_prompt(question, memory_text), lmem=mem, look_text=text))
            write(dest / 'scores.json', value)
            done += 1
            print(json.dumps(dict(shard=shard, completed=done, id=uid, phrase=gen['phrase'], rule=p['rule'],
                                  gen_s=round(gen_s, 1), score_s=round(value['scoring_seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=done, planned=planned, pid=os.getpid()))


def phrase_leak(out, u, words):
    q = read(out / 'cases' / u / 'question.json')
    opts = set(lm.question_words(' '.join(q.get('options') or [])))
    return bool(set(words) & (opts - set(lm.question_words(q['question']))))


def report(out):
    results = {}
    for f in out.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        if r['question_id'] in results:
            raise ValueError('Question done twice')
        results[r['question_id']] = r
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=lk.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        wl2 = {}
        for f in SOURCE.glob('shards/s*/runs/*/scores.json'):
            r = read(f); wl2[r['question_id']] = r
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: dict({a: results[u][a]['normalized'] for a in lk.ARMS},
                          **{a: wl2[u][a]['normalized'] for a in lk.SHARED}) for u in ids}
        found = [u for u in ids if results[u]['plan']['found']]
        subsets = dict(found=found, not_found=[u for u in ids if u not in set(found)],
                       lmem_key_margin_lt_03=[u for u in ids if lk.margin(scores[u]['lmem+key']) < .3])
        value.update(lk.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], subsets))
        value['agreement_with_wl2_lmem_key'] = sum(
            lm.argmax(results[u]['lmem+key']['normalized']) == lm.argmax(wl2[u]['lmem+key']['normalized']) for u in ids)
        rs = [results[u] for u in ids]
        value['lookup_stats'] = dict(
            found=len(found), empty_phrase=sum(not r['generation']['phrase'] for r in rs),
            unfinished_generation=sum(not r['generation']['finished'] for r in rs),
            mean_found_seconds=sum(len(results[u]['plan']['found']) for u in found) / max(len(found), 1),
            phrase_word_only_in_options=sum(phrase_leak(out, u, results[u]['plan']['words']) for u in ids))
    if results:
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in lk.ARMS}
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
