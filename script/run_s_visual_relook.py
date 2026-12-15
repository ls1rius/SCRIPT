"""Scheme S v1 on the 500 questions: visual re-look on top of the R+ ranked_rq reader input.

Base = R+ (scheme R 0-9 scoring with the rq rewrite on the Q4+ kept rows, 60% budget, chronological),
rebuilt from the R+ roots and checked against the unchanged rank/budget path. Method in
script_core/s_visual_relook.py.

  prepare   CPU. --parents <R+ shard roots>
  supervise --shard i --shards n --gpu 0123
  report    CPU. Gold labels are read only here.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_reader_calibration as calib
from script_core import frame_probe as fp
from script_core import observation_scores as score
from script_core import s_visual_relook as s
from script_core import unit_stats
from script_core.q4_reader_replay import atomic_write as write, reader_input

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_s_visual_relook.py'
WORK = Path('/mnt/ssd2/hli/work/workdirs/VideoAgent')
FRAME_PROBE = WORK / 'frame-probe-A-500-20261113-r1'
FRAMES = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema_frames')
BASE_ARM = 'ranked_rq'
PRIMARY = ('relook_obs (selective, threshold chosen on Dev-300) vs base on Rest-200: >= 4 more correct and exact '
           'McNemar p < .05. Secondary: relook_obs vs uniform_obs (does targeting matter), targeted_frames vs '
           'uniform_frames, every arm always-on.')


def prepare(out, parents):
    if out.exists():
        raise ValueError('Use a new directory')
    from transformers import AutoTokenizer
    found = {}
    for p in parents:
        if not read(p / 'report.json').get('complete') and not all(
                (p / 'runs' / u / 'result.json').exists() for u in read(p / 'cohort.json')):
            raise ValueError('R+ root is not complete: ' + str(p))
        base.verify(p)
        for uid in read(p / 'cohort.json'):
            if uid in found:
                raise ValueError('Question in two R+ roots: ' + uid)
            found[uid] = p
    ids = read(FRAME_PROBE / 'cohort.json')
    if set(ids) != set(found):
        raise ValueError('R+ roots do not cover the 500 questions')
    cfg = read(parents[0] / 'qa_config.json')
    tok = AutoTokenizer.from_pretrained(cfg['models']['vlm'], local_files_only=True)
    count = lambda f: len(tok.apply_chat_template([dict(role='system', content=f['head']), dict(role='user',
                          content=f['prompts'][0])], tokenize=True, add_generation_prompt=True))
    out.mkdir(parents=True)
    for uid in ids:
        p = found[uid]
        src, prior = p / 'cases' / uid, read(p / 'runs' / uid / 'result.json')
        q, original, pool = read(src / 'question.json'), read(src / 'original_qa.json'), read(src / 'pool_input.json')
        rows, chosen = pool['rows'], set(prior['selected'][BASE_ARM])
        base_rows = [r for r in rows if r['source_id'] in chosen]
        again = score.fit_budget(original, rows, score.rank(rows, prior['levels']['rq']), prior['budget'], count)
        if [r['source_id'] for r in again[0]] != [r['source_id'] for r in base_rows]:
            raise ValueError('R+ ranked_rq selection is not reproduced for ' + uid)
        final = reader_input(original, base_rows)
        if final != again[1]:
            raise ValueError('R+ ranked_rq reader input is not reproduced for ' + uid)
        missing = [t for t in range(s.CLIP_SECONDS) if not (FRAMES / uid / f'{t}.jpg').exists()]
        if missing:
            raise ValueError(f'{uid}: {len(missing)} frames missing')
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        write(case / 'case.json', dict(question_id=uid, question=q['question'], options=q['options'], base_final=final,
              base_selected=prior['selected'][BASE_ARM], prior_base=prior[BASE_ARM]['normalized'], parent=str(p),
              unit_check=unit_stats.option_checks(rows, q['options'], frames=s.FRAMES),
              parent_files={str(x): sha(x) for x in (src / 'question.json', src / 'original_qa.json',
                                                     src / 'pool_input.json', p / 'runs' / uid / 'result.json')}))
        shutil.copyfile(src / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
    write(out / 'cohort.json', ids)
    for name in ('cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(FRAME_PROBE / name, out / name)
    write(out / 'qa_config.json', cfg)
    write(out / 'experiment.json', dict(
        version=s.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), parents=[str(p) for p in parents],
        base=f'R+ {BASE_ARM}: scheme R 0-9 scores (original question + rq focus) on the Q4+ kept rows (kept_time), '
             '60% evidence-token budget, chronological; rebuilt and checked against the rank/budget path',
        frames=dict(count=s.FRAMES, height=s.FRAME_HEIGHT, source=str(FRAMES), uniform_seconds=s.uniform_seconds()),
        prompts=dict(plan=s.PLAN_PROMPT, observe=s.OBSERVE_PROMPT, frame_note=s.FRAME_NOTE),
        decoding=dict(plan=f'greedy, <= {s.PLAN_MAX_TOKENS} tokens', observe=f'greedy, <= {s.OBSERVE_MAX_TOKENS} tokens'),
        arms=list(s.ARMS), thresholds=list(s.THRESHOLDS), primary=PRIMARY,
        unit_check='unit_stats.option_checks over all pool rows of the parent (not only the selected 60%)',
        plan_failure='unparsable detail -> the question text is the detail; unparsable or ALL times -> uniform frames; '
                     'both counted, nothing retried',
        cautions=['the planner sees the options (as the reader does); the observer sees only the detail',
                  'the 500 questions were analysed before; diagnostic, not an unseen holdout'],
        resource=dict(admission_mib=base.ADMISSION_MIB, physical_pool_mib=base.POOL_MIB),
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids))


def verify(out):
    for rel, expected in read(out / 'frozen_hashes.json').items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen file changed: ' + rel)


# ---------------------------------------------------------------- GPU worker

class Vision:
    def __init__(self, scorer, processor):
        self.s, self.processor, self.torch = scorer, processor, scorer.torch
        self.model = scorer.qa.model
        self.pad = scorer.qa.tokenizer.convert_tokens_to_ids('<|image_pad|>')

    def frames(self, uid, seconds):
        from PIL import Image
        out, record = [], []
        for t in seconds:
            path = FRAMES / uid / f'{t}.jpg'
            record.append(dict(time=t, sha256=sha(path)))
            with Image.open(path) as im:
                out.append(im.convert('RGB').resize(s.frame_size(*im.size), Image.Resampling.LANCZOS))
        return out, record

    def _image_check(self, enc, images):
        expected = sum(int(g.prod()) for g in enc.image_grid_thw) // 4 if images else 0
        if int((enc.input_ids == self.pad).sum()) != expected:
            raise ValueError('Image token count mismatch')
        return expected

    def generate(self, content, images, max_new):
        torch = self.torch
        text = self.processor.apply_chat_template([dict(role='user', content=content)], tokenize=False,
                                                  add_generation_prompt=True)
        enc = self.processor(text=[text], images=images or None, return_tensors='pt')
        self._image_check(enc, images)
        if enc.input_ids.shape[1] + max_new > self.s.limit:
            raise ValueError('Input exceeds configured capacity; no truncation')
        enc = enc.to(self.model.device)
        t0 = time.monotonic()
        with torch.inference_mode():
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=max_new)
        new = gen[0, enc.input_ids.shape[1]:].tolist()
        eos = {self.processor.tokenizer.eos_token_id, self.processor.tokenizer.convert_tokens_to_ids('<|im_end|>')}
        return dict(text=self.processor.tokenizer.decode(new, skip_special_tokens=True).strip(),
                    input_tokens=int(enc.input_ids.shape[1]), output_tokens=len(new),
                    finished=any(t in eos for t in new), seconds=time.monotonic() - t0)

    def plan(self, prompt):
        return self.generate([{'type': 'text', 'text': prompt}], [], s.PLAN_MAX_TOKENS)

    def observe(self, detail, seconds, images):
        content = []
        for t in seconds:
            content += [{'type': 'text', 'text': f'Frame at {t}s:'}, {'type': 'image'}]
        content.append({'type': 'text', 'text': s.OBSERVE_PROMPT.format(detail=detail)})
        return self.generate(content, images, s.OBSERVE_MAX_TOKENS)

    def letters(self, final, seconds, images, note):
        torch = self.torch
        content = []
        if images:
            content.append({'type': 'text', 'text': s.FRAME_NOTE[note].format(n=len(images))})
            for t in seconds:
                content += [{'type': 'text', 'text': f'Frame at {t}s:'}, {'type': 'image'}]
        content.append({'type': 'text', 'text': final['prompts'][0]})
        messages = [dict(role='system', content=final['head']), dict(role='user', content=content)]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.processor(text=[text], images=images or None, return_tensors='pt')
        image_tokens = self._image_check(enc, images)
        ids = torch.cat([enc.input_ids, torch.tensor([self.s.prefix], dtype=enc.input_ids.dtype)], dim=1)
        if ids.shape[1] > self.s.limit:
            raise ValueError('Input exceeds configured capacity; no truncation')
        kwargs = dict(input_ids=ids.to(self.model.device), attention_mask=torch.ones_like(ids).to(self.model.device),
                      logits_to_keep=1)
        if images:
            kwargs.update(pixel_values=enc.pixel_values.to(self.model.device, dtype=self.model.dtype),
                          image_grid_thw=enc.image_grid_thw.to(self.model.device))
        with torch.inference_mode():
            out = self.model(**kwargs)
        logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        raw = [float(logp[i]) for i in self.s.letters]
        return dict(raw=raw, normalized=calib.rc.renormalize(raw), tokens=int(ids.shape[1]), image_tokens=image_tokens)


def visual_gate(folder, uid, case, scorer, vision):
    """No benchmark accuracy: processor text path reproduces the plain scorer; frames enter; generation is
    deterministic and ends; an observation line changes only the evidence block."""
    plain = scorer.letters_of(case['base_final'])
    via = vision.letters(case['base_final'], [], [], 'uniform')
    seconds = s.uniform_seconds()
    images, _ = vision.frames(uid, seconds)
    framed = vision.letters(case['base_final'], seconds, images, 'uniform')
    a = vision.observe('What objects are in C\'s hands?', seconds, images)
    b = vision.observe('What objects are in C\'s hands?', seconds, images)
    checks = dict(processor_path_same_tokens=via['tokens'] == plain['tokens'],
                  processor_path_same_scores=max(abs(x - y) for x, y in zip(via['raw'], plain['raw'])) < 1e-3,
                  frames_entered=framed['image_tokens'] > 0 and framed['tokens'] > plain['tokens'],
                  observation_nonempty_and_ended=bool(a['text']) and a['finished'],
                  observation_repeatable=a['text'] == b['text'])
    value = dict(at=now(), passed=all(checks.values()), checks=checks, question_id=uid, observation=a['text'],
                 benchmark_accuracy_used=False)
    write(folder / 'visual_gate.json', value)
    if not value['passed']:
        raise RuntimeError('Visual gate failed')


def work(out, shard, shards):
    verify(out)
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
    vision = Vision(scorer, processor)
    visual_gate(gate / 'validation', ids[0], read(out / 'cases' / ids[0] / 'case.json'), scorer, vision)
    mine = ids[shard::shards]
    for index, uid in enumerate(mine):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
              planned=len(mine), stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
        t0 = time.monotonic()
        case = read(out / 'cases' / uid / 'case.json')
        final = case['base_final']
        value = dict(question_id=uid)
        value['base'] = scorer.letters_of(final)
        plan = vision.plan(s.plan_prompt(final, case['question'], case['options'], value['base']['normalized']))
        detail, times = s.parse_plan(plan['text'])
        value['plan'] = dict(plan, detail=detail, times=times, detail_fallback=detail is None)
        detail = detail or case['question']
        targeted, how = s.targeted_seconds(times)
        uniform = s.uniform_seconds()
        t_images, t_record = vision.frames(uid, targeted)
        u_images, u_record = vision.frames(uid, uniform)
        obs_t, obs_u = vision.observe(detail, targeted, t_images), vision.observe(detail, uniform, u_images)
        value['frames'] = dict(targeted=t_record, uniform=u_record, selection=how)
        value['observations'] = dict(targeted=obs_t, uniform=obs_u)
        value['relook_obs'] = scorer.letters_of(s.with_observation(final, targeted, obs_t['text']))
        value['uniform_obs'] = scorer.letters_of(s.with_observation(final, uniform, obs_u['text']))
        value['targeted_frames'] = vision.letters(final, targeted, t_images, 'targeted')
        value['uniform_frames'] = vision.letters(final, uniform, u_images, 'uniform')
        check = case['unit_check']
        if check:
            c_images, c_record = vision.frames(uid, check['seconds'])
            obs_c = vision.observe(check['detail'], check['seconds'], c_images)
            value['frames']['unit'] = c_record
            value['observations']['unit'] = obs_c
            value['unit_obs'] = scorer.letters_of(s.with_observation(final, check['seconds'], obs_c['text']))
        else:
            value['unit_obs'] = dict(value['base'], no_unit_check=True)
        sync()
        value.update(base_reproduces_rplus=fp.argmax(value['base']['normalized']) == fp.argmax(case['prior_base']),
                     seconds=time.monotonic() - t0, complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'result.json', value)
        print(json.dumps(dict(shard=shard, completed=index + 1, id=uid, how=how,
                              seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(mine), planned=len(mine),
                                         pid=os.getpid()))


def supervise(out, shard, shards, gpus):
    from script.gpu_queue import acquire
    verify(out)
    control = out / 'control' / f's{shard}'
    if control.exists():
        raise ValueError('Already launched; do not restart')
    control.mkdir(parents=True)
    policy = dict(preference=list(gpus), minimum_free_mib=base.ADMISSION_MIB, stable_observations=3)
    write(control / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, resource_policy=policy))
    update = lambda state, **v: write(control / 'queue_status.json', dict(at=now(), state=state, controller_pid=os.getpid(), **v))
    progress_path = out / 'shards' / f's{shard}' / 'progress.json'
    try:
        update('waiting_for_gpu')
        with acquire(policy, lambda x: update('waiting_for_gpu', **x)) as (lease, _):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease['uuid'], VIDEOAGENT_GPU_LEASE=lease['reservation_id'],
                       VIDEOAGENT_PHYSICAL_CUDA_POOL='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
            with (control / 'worker.log').open('x') as log:
                child = subprocess.Popen([sys.executable, str(ROOT / ENTRY), 'work', '--out', str(out), '--shard',
                                          str(shard), '--shards', str(shards)], cwd=ROOT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT)
                while child.poll() is None:
                    progress = read(progress_path) if progress_path.exists() else None
                    update('running', gpu=lease, worker_pid=child.pid, progress=progress)
                    if progress and progress.get('state') == 'running':
                        if time.time() - progress['stage_started_unix'] > progress['hard_allowance_seconds']:
                            child.kill()
                            raise RuntimeError('Question exceeded its hard allowance')
                    time.sleep(10)
                if child.returncode:
                    raise RuntimeError(f'Worker exited {child.returncode}; see worker.log')
        update('complete')
    except BaseException as e:
        write(control / 'failure.json', dict(at=now(), error=repr(e)))
        update('failed', error=repr(e))
        raise


def report(out):
    results = {}
    for f in out.glob('shards/s*/runs/*/result.json'):
        r = read(f)
        if r['question_id'] in results:
            raise ValueError('Question done twice')
        results[r['question_id']] = r
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=s.VERSION, primary=PRIMARY, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: {a: results[u][a]['normalized'] for a in s.ARMS} for u in ids}
        value.update(s.evaluate(scores, gold, cohorts['dev'], cohorts['rest']))
    if results:
        rs = list(results.values())
        mean = lambda xs: sum(xs) / len(xs)
        value['base_reproduces_rplus'] = sum(r['base_reproduces_rplus'] for r in rs)
        value['plan'] = dict(detail_fallback=sum(r['plan']['detail_fallback'] for r in rs),
                             unfinished=sum(not r['plan']['finished'] for r in rs),
                             selection={k: sum(r['frames']['selection'] == k for r in rs)
                                        for k in sorted({r['frames']['selection'] for r in rs})})
        value['not_visible'] = {k: sum('not visible' in r['observations'][k]['text'].lower() for r in rs)
                                for k in ('targeted', 'uniform')}
        value['unit_checks'] = sum('unit' in r['observations'] for r in rs)
        value['mean_seconds'] = mean([r['seconds'] for r in rs])
        value['mean_tokens'] = {a: mean([r[a]['tokens'] for r in rs]) for a in s.ARMS}
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parents', type=Path, nargs='+', required=True)
    sub.add_parser('report').add_argument('--out', type=Path, required=True)
    w = sub.add_parser('work')
    w.add_argument('--out', type=Path, required=True)
    w.add_argument('--shard', type=int, required=True); w.add_argument('--shards', type=int, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True)
    v.add_argument('--shard', type=int, default=0); v.add_argument('--shards', type=int, default=1)
    v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(a.out, a.parents), indent=1))
    elif a.cmd == 'work':
        work(a.out, a.shard, a.shards)
    elif a.cmd == 'supervise':
        supervise(a.out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(a.out), indent=1))


if __name__ == '__main__':
    main()
