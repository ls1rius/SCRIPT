"""Plan C with a 32B captioner: Qwen2.5-VL-32B writes the question-agnostic narration, 32B reads it.

Single change from plan C (script_core/vlm_captions.py, vlm-captions-C-v1): the captioner model (7B -> 32B).
Same 18 windows x 5 frames (every 2 s, height 364), same prompt, greedy, max 256 new tokens, same parser and
reader-row builder (text never rewritten), same reader input builder, same batch of 6 windows. The question and options are never shown to the captioner.

Reader: 32B (script/run_reader_32b.Reader32), letter scoring. Arms:
  c32            32B-written narration only
  c32+F_h364     32B narration + uniform 16 frames at height 364
  c7             plan C 7B-written narration (archived qcap input), read by 32B
  c7+F_h364      7B narration + the same frames
References (other runs, same 32B reader and scoring): LaViLa full 316 (reader-32b r2), qonly+F_h364 378
(reader-32b-plus), human 421 (reader-narration-32b).

  prepare / supervise --gpu 013 / report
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
from script import run_reader_32b as r32
from script import run_reader_32b_plus as plus
from script import run_reader_narration as narr
from script import run_frame_clean as clean
from script_core import vlm_captions as vc
from script_core import q4_reader_replay as parent_core
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_32b.py'
VERSION = 'vlm-captions-C-32b-captioner-v5-rest-first'
PLAN_C = [clean.WORK / f'vlm-captions-C-500-20261114-r1-s{i}' for i in (0, 1)]
PARENT = r32.PARENT
BATCH = 6                    # same as plan C (r1 used 9; never ran)
# adaptive split (r2): per-GPU leases sized from the current free memory of up to 3 GPUs
WEIGHTS_MIB = 68608          # sum of per-GPU weight caps (weights are 64 GiB; r3 failed with 62 GiB of caps)
MIN_PER_GPU_MIB = 7168
MAX_PER_GPU_MIB = 47104
MAX_GPUS = 4
WEIGHT_MARGIN_MIB = 4096     # lease minus this = accelerate max_memory for weights on that GPU
SLACK_MIB = 0                # extra free memory required per GPU beyond the lease (other users may grow)
SPECS = {'c32': ('c32', False), 'c32+F_h364': ('c32', True), 'c7': ('c7', False), 'c7+F_h364': ('c7', True)}
ARMS = tuple(SPECS)
REFS = {'full (LaViLa)': (clean.WORK / 'reader-32b-500-20261128-r2', 'full'),
        'qonly+F_h364': (clean.WORK / 'reader-32b-plus-500-20261128-r1', 'qonly+F_h364'),
        'human': (clean.WORK / 'reader-narration-32b-500-20261128-r2', 'human')}


def plan_c_root(uid):
    for r in PLAN_C:
        if (r / 'cases' / uid).exists():
            return r
    raise ValueError('Not in plan C: ' + uid)


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(PARENT / 'cohort.json')
    out.mkdir(parents=True)
    for uid in ids:
        pc, case = plan_c_root(uid), out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        for name in ('caption_frames.json', 'original_qa.json', 'question.json'):
            shutil.copyfile(pc / 'cases' / uid / name, case / name)
        c7 = read(pc / 'runs' / uid / 'qcap_input.json')
        write(case / 'arms' / 'c7.json', dict(final_input=c7['final_input'], rows=c7['rows'],
                                              source=str(pc / 'runs' / uid / 'qcap_input.json')))
        shutil.copyfile(PARENT / 'cases' / uid / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
        shutil.copyfile(PARENT / 'cases' / uid / 'frames_u16.json', case / 'frames_u16.json')
        if read(case / 'arms' / 'c7.json')['final_input']['head'] != read(case / 'arms' / 'question_only.json')['final_input']['head']:
            raise ValueError('Reader head differs for ' + uid)
    for name in ('cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(PARENT / name, out / name)
    cohorts = read(PARENT / 'cohorts.json')
    ids = list(cohorts['rest']) + list(cohorts['dev'])        # r5: Rest-200 first (32B captioning ~3 min / clip)
    if sorted(ids) != sorted(read(PARENT / 'cohort.json')):
        raise ValueError('Cohorts do not cover the cohort')
    write(out / 'cohort.json', ids)
    write(out / 'experiment.json', dict(order='rest-200 first, then dev-300',
        version=VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms={a: list(v) for a, v in SPECS.items()},
        captioner=str(r32.MODEL), reader=str(r32.MODEL), plan_c=[str(r) for r in PLAN_C],
        captioning=dict(windows=18, frames_per_window=5, step=vc.FRAME_STEP, height=vc.FRAME_HEIGHT, prompt=vc.PROMPT,
                        max_new_tokens=vc.MAX_NEW_TOKENS, batch_windows=BATCH, greedy=True),
        references={k: f'{r} [{a}]' for k, (r, a) in REFS.items()},
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'captioner never sees the question or options'],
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


class Captioner32:
    def __init__(self, reader):
        self.r = reader
        self.processor = reader.processor
        self.processor.tokenizer.padding_side = 'left'

    def images(self, frames):
        from PIL import Image
        out = []
        for f in frames:
            if sha(f['path']) != f['sha256']:
                raise ValueError('Frame changed: ' + f['path'])
            with Image.open(f['path']) as im:
                out.append(im.convert('RGB').resize(vc.frame_size(*im.size), Image.Resampling.LANCZOS))
        return out

    def batch(self, groups):
        torch, model = self.r.torch, self.r.model
        texts, images = [], []
        for frames in groups:
            content = []
            for f in frames:
                content += [{'type': 'text', 'text': f"Frame at {f['time']}s:"}, {'type': 'image'}]
            content.append({'type': 'text', 'text': vc.PROMPT})
            texts.append(self.processor.apply_chat_template([dict(role='user', content=content)],
                                                            tokenize=False, add_generation_prompt=True))
            images += self.images(frames)
        device = model.get_input_embeddings().weight.device
        enc = self.processor(text=texts, images=images, padding=True, return_tensors='pt').to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=vc.MAX_NEW_TOKENS)
        new = gen[:, enc.input_ids.shape[1]:]
        tok = self.processor.tokenizer
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>')}
        out = []
        for i, row in enumerate(new.tolist()):
            out.append(dict(text=tok.decode(row, skip_special_tokens=True), finished=any(t in eos for t in row),
                            input_tokens=int(enc.attention_mask[i].sum()),
                            output_tokens=sum(1 for t in row if t != tok.pad_token_id)))
        return out

    def clip(self, groups):
        out = []
        for i in range(0, len(groups), BATCH):
            out += self.batch(groups[i:i + BATCH])
        return out


def work(out):
    clean.verify(out)
    narr.configure('32b')
    r32.ENTRY = ENTRY
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    t0 = time.monotonic()
    leases = [int(x) for x in os.environ['VIDEOAGENT_LEASES_MIB'].split(',')]
    max_memory = {i: f'{(m - WEIGHT_MARGIN_MIB) // 1024}GiB' for i, m in enumerate(leases)}
    reader = r32.Reader32(max_memory, device_map='sequential')   # r2: 'auto' balanced and offloaded to disk
    torch = reader.torch
    reserved = [narr.reserve_headroom_one(torch, i, m) for i, m in enumerate(leases)]
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), load_seconds=time.monotonic() - t0, reserved_mib=reserved,
                                      leases_mib=leases, max_memory=max_memory,
                                      device_map={k: str(v) for k, v in reader.model.hf_device_map.items()}))
    cap = Captioner32(reader)
    ids = read(out / 'cohort.json')
    # anchor gate: question 0 qonly+F_h364 reproduces reader-32b-plus
    case0 = out / 'cases' / ids[0]
    f0 = read(case0 / 'frames_u16.json')
    a0 = reader.letters_of(read(case0 / 'arms' / 'question_only.json')['final_input'], f0, plus.sized(f0, 364))
    prior = read(REFS['qonly+F_h364'][0] / 'shards' / 's0' / 'runs' / ids[0] / 'scores.json')['qonly+F_h364']
    diff = max(abs(x - y) for x, y in zip(a0['raw'], prior['raw']))
    gate = dict(anchor_reproduces=diff < 0.1 and rc.argmax(a0['normalized']) == rc.argmax(prior['normalized']))
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        groups = read(case / 'caption_frames.json')
        s = time.monotonic()
        generated = cap.clip(groups)
        caption_seconds = time.monotonic() - s
        rows, counts = vc.rows_of([([f['time'] for f in g], x['text']) for g, x in zip(groups, generated)])
        if index == 0:
            gate.update(caption_parsed_majority=counts['parsed'] >= counts['lines'] / 2,
                        caption_not_mostly_empty=counts['empty_windows'] <= len(groups) // 2,
                        caption_mostly_finished=sum(x['finished'] for x in generated) >= len(groups) // 2)
            write(folder / 'gate.json', dict(at=now(), passed=all(gate.values()), checks=gate, anchor_diff=diff,
                                             counts=counts, generated=generated, benchmark_accuracy_used=False))
            if not all(gate.values()):
                raise RuntimeError('Gate failed: ' + json.dumps(gate))
        if not rows:
            raise RuntimeError('No narration lines for ' + uid)
        vc.check_rows(rows)
        finals = dict(c32=parent_core.reader_input(read(case / 'original_qa.json'), rows),
                      c7=read(case / 'arms' / 'c7.json')['final_input'])
        frames = read(case / 'frames_u16.json')
        imgs = plus.sized(frames, 364)
        value = dict(question_id=uid)
        s = time.monotonic()
        for arm, (t, with_frames) in SPECS.items():
            value[arm] = reader.letters_of(finals[t], frames, imgs if with_frames else [])
        value.update(caption_seconds=caption_seconds, scoring_seconds=time.monotonic() - s, rows=len(rows), counts=counts,
                     unfinished_windows=sum(not x['finished'] for x in generated), complete=True, at=now(),
                     peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())])
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'captions.json', dict(windows=groups, generated=generated, rows=rows, counts=counts))
        write(dest / 'c32_input.json', dict(arm='c32', rows=rows, final_input=finals['c32']))
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, rows=len(rows), caption_seconds=round(caption_seconds, 1))),
              flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids),
                                         pid=os.getpid()))


def plan_split(gpus):
    """From a snapshot of effective free memory: GPUs by free memory, leases until weight caps reach WEIGHTS_MIB."""
    from script.gpu_queue import inventory, preferences
    gpus = preferences(dict(preference=gpus))
    from script import gpu_shared_queue as q
    with q.locked_registry() as leases:
        rows = inventory(); free, _ = q.effective_free(rows, leases, q.process_snapshot(), q.allocations())
    avail = sorted(((min(free[g] - 1024 - SLACK_MIB, MAX_PER_GPU_MIB), g) for g in gpus if g in free), reverse=True)
    plan, caps = [], 0
    for f, g in avail[:MAX_GPUS]:
        if f < MIN_PER_GPU_MIB or caps >= WEIGHTS_MIB:
            break
        need = WEIGHTS_MIB - caps + WEIGHT_MARGIN_MIB
        size = max(MIN_PER_GPU_MIB, min(f, need))
        size = (size // 1024) * 1024 + (1024 if size % 1024 else 0)
        size = min(size, (f // 1024) * 1024)
        plan.append((g, size)); caps += ((size - WEIGHT_MARGIN_MIB) // 1024) * 1024
    return (plan if caps >= WEIGHTS_MIB else None), free


def supervise(out, gpus):
    from contextlib import ExitStack
    import subprocess
    from script.gpu_queue import acquire
    clean.verify(out)
    control = out / 'control'
    if control.exists():
        raise ValueError('Already launched; do not restart')
    control.mkdir(parents=True)
    update = lambda state, **v: write(control / 'queue_status.json', dict(at=now(), state=state,
                                                                          controller_pid=os.getpid(), **v))
    write(control / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, gpus=gpus,
                                        weights_mib=WEIGHTS_MIB, min_per_gpu_mib=MIN_PER_GPU_MIB))
    progress_path = out / 'shards' / 's0' / 'progress.json'
    try:
        while True:
            plan, free = plan_split(gpus)
            if plan:
                break
            update('waiting_for_gpu', step='planning split', effective_free_mib=free, weights_mib=WEIGHTS_MIB)
            time.sleep(30)
        with ExitStack() as stack:
            leases = []
            for g, size in plan:
                policy = dict(preference=[g], minimum_free_mib=size, stable_observations=3)
                update('waiting_for_gpu', step=f'lease on GPU{g} ({size} MiB)', plan=plan, held=leases)
                lease, _ = stack.enter_context(acquire(policy, lambda x: update(
                    'waiting_for_gpu', step=f'lease on GPU{g}', plan=plan, held=leases, **x)))
                leases.append(dict(lease, lease_mib=size))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(x['uuid'] for x in leases),
                       VIDEOAGENT_LEASES_MIB=','.join(str(x['lease_mib']) for x in leases),
                       TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       OMP_NUM_THREADS='4', PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
            with (control / 'worker.log').open('x') as log:
                child = subprocess.Popen([sys.executable, str(ROOT / ENTRY), 'work', '--out', str(out)], cwd=ROOT,
                                         env=env, stdout=log, stderr=subprocess.STDOUT)
                while child.poll() is None:
                    progress = read(progress_path) if progress_path.exists() else None
                    update('running', gpus=leases, worker_pid=child.pid, progress=progress)
                    time.sleep(15)
            if child.returncode != 0:
                raise RuntimeError(f'worker exited {child.returncode}')
        update('complete')
    except BaseException as e:
        write(control / 'failure.json', dict(at=now(), error=repr(e)))
        update('failed', error=repr(e))
        raise


def ref_pred(name, ids):
    root, arm = REFS[name]
    out = {}
    roots = [root] + [Path(r) for r in read(root / 'experiment.json').get('continues', [])]
    for r in roots:
        for f in r.glob('shards/s*/runs/*/scores.json'):
            d = read(f)
            out[d['question_id']] = rc.argmax(d[arm]['normalized'])
    return {u: out[u] for u in ids}


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if results:
        rs = list(results.values())
        value['mean_caption_seconds'] = sum(r['caption_seconds'] for r in rs) / len(rs)
        value['mean_rows'] = sum(r['rows'] for r in rs) / len(rs)
        value['unfinished_windows'] = sum(r['unfinished_windows'] for r in rs)
        value['parse_counts'] = {k: sum(r['counts'][k] for r in rs) for k in rs[0]['counts']}
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in ARMS}
    cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
    rest_done = all(u in results for u in cohorts['rest'])
    value['rest_complete'] = rest_done
    if rest_done:
        groups = dict(rest=cohorts['rest'])
        if value['complete']:
            groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        ids = [u for g in groups.values() for u in g if u in results]
        ids = list(dict.fromkeys(ids))
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        refs = {k: ref_pred(k, ids) for k in REFS}
        count = lambda p: {g: sum(p[u] == int(gold[u]) for u in us) for g, us in groups.items()}
        value['correct'] = {a: count(p) for a, p in pred.items()}
        value['correct_references'] = {k: count(p) for k, p in refs.items()}
        comps = [('c32 vs c7 (captioner 32B vs 7B)', pred['c32'], pred['c7']),
                 ('c32 vs LaViLa full', pred['c32'], refs['full (LaViLa)']),
                 ('c32 vs human', pred['c32'], refs['human']),
                 ('c32+F_h364 vs qonly+F_h364', pred['c32+F_h364'], refs['qonly+F_h364']),
                 ('c32 vs qonly+F_h364', pred['c32'], refs['qonly+F_h364']),
                 ('c7+F_h364 vs qonly+F_h364', pred['c7+F_h364'], refs['qonly+F_h364'])]
        value['comparisons'] = []
        for name, a, b in comps:
            r = {g: paired(a, b, us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=name, helps_on_rest=helps(r['rest']), **r))
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('prepare', 'report', 'work'):
        sub.add_parser(c).add_argument('--out', type=Path, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True)
    v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out), indent=1))
    elif a.cmd == 'work':
        work(out)
    elif a.cmd == 'supervise':
        supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
