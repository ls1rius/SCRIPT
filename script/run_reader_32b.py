"""Reader scale probe: the same inputs and letter scoring with Qwen2.5-VL-32B-Instruct instead of the 7B reader.

Inputs (frozen copies from reader-tta, which copied frame-sim / frame-clean):
  qonly      question-only reader input, no frames        (7B: frame-clean qonly)
  full       all 180 s LaViLa captions, no frames         (7B: frame-clean full)
  qonly+F    question-only + uniform 16 frames, height 252 (7B: frame-clean qonly+F)
  full+F     all captions + the same 16 frames            (7B: frame-clean full+F)
Same chat format, frame note, frame labels, answer prefix "prediction:" and renormalized A..E log-probs as the 7B
runs (script/run_frame_probe.FrameScorer, script/run_reader_calibration.Scorer). No generation, no retry.

The 32B model (bf16, ~64 GB) is split over GPU_COUNT GPUs with accelerate device_map, each GPU admitted through the
shared memory-reservation queue (one lease per GPU, all held by one process). The physical CUDA pool is not used here.

  prepare   CPU.
  supervise --gpu 0123
  report    CPU. Gold labels are read only here; 7B comparison read from frame-clean.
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
from script import run_frame_clean as clean
from script_core import frame_probe as fp
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_reader_32b.py'
VERSION = 'reader-scale-qwen25vl-32b-v1'
MODEL = Path('/mnt/ssd2/hli/work/checkpoints/Qwen/Qwen2.5-VL-32B-Instruct')
MODEL_7B = Path('/mnt/ssd2/hli/work/checkpoints/Qwen/Qwen2.5-VL-7B-Instruct')
PARENT = clean.WORK / 'reader-tta-500-20261128-r1'
FRAME_CLEAN = clean.WORK / 'frame-clean-500-20261126-r1'
TEXT_FILES = dict(qonly='question_only', full='full180_time')
ARMS = ('qonly', 'full', 'qonly+F', 'full+F')
SEVEN_B = {'qonly': 'qonly', 'full': 'full', 'qonly+F': 'qonly+F', 'full+F': 'full+F'}
GPU_COUNT = 3
LEASE_MIB = 28672
PER_GPU = '23GiB'
MAX_INPUT = 32768


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(PARENT / 'cohort.json')
    out.mkdir(parents=True)
    for uid in ids:
        src, case = PARENT / 'cases' / uid, out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        for f in TEXT_FILES.values():
            shutil.copyfile(src / 'arms' / f'{f}.json', case / 'arms' / f'{f}.json')
        shutil.copyfile(src / 'frames_u16.json', case / 'frames.json')
        shutil.copyfile(src / 'question.json', case / 'question.json')
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(PARENT / name, out / name)
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(ARMS), model=str(MODEL),
        dtype='bfloat16', attention='sdpa', device_map=f'auto over {GPU_COUNT} GPUs, max_memory {PER_GPU} each',
        frames=dict(count=16, height=fp.FRAME_HEIGHT, note=fp.FRAME_NOTE), parent=str(PARENT),
        comparison_7b=str(FRAME_CLEAN),
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (32B vs 7B, same arm)',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'the reader model changes: results are about reader scale, not about SCRIPT components'],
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


class Reader32:
    def __init__(self, max_memory=None, device_map='auto'):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, torch_dtype=torch.bfloat16, attn_implementation='sdpa', device_map=device_map,
            max_memory=max_memory or {i: PER_GPU for i in range(GPU_COUNT)}, local_files_only=True).eval()
        placed = set(str(v) for v in self.model.hf_device_map.values())
        if placed & {'cpu', 'disk', 'meta'}:
            raise RuntimeError('Weights not all on GPU: ' + str(sorted(placed)))
        tok = self.processor.tokenizer
        encode = lambda s: tok.encode(s, add_special_tokens=False)
        self.prefix, self.letters = rc.letter_token_ids(encode)
        self.pad = tok.convert_tokens_to_ids('<|image_pad|>')

    def images(self, frames):
        from PIL import Image
        out = []
        for f in frames:
            if sha(f['path']) != f['sha256']:
                raise ValueError('Frame changed: ' + f['path'])
            with Image.open(f['path']) as im:
                out.append(im.convert('RGB').resize(fp.frame_size(*im.size), Image.Resampling.LANCZOS))
        return out

    def letters_of(self, final, frames, images):
        """Same message layout as run_frame_probe.FrameScorer.encode; no images -> plain text content."""
        torch = self.torch
        if images and final.get('untimed_frames', False):
            from script_core.untimed_order import untimed_content
            content = untimed_content(len(images), final['prompts'][0])
        elif images:
            content = [{'type': 'text', 'text': fp.FRAME_NOTE.format(n=len(images))}]
            for f in frames:
                content += [{'type': 'text', 'text': f"Frame at {f['time']}s:"}, {'type': 'image'}]
            content.append({'type': 'text', 'text': final['prompts'][0]})
        else:
            content = final['prompts'][0]
        messages = [dict(role='system', content=final['head']), dict(role='user', content=content)]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.processor(text=[text], images=images or None, return_tensors='pt')
        ids = torch.cat([enc.input_ids, torch.tensor([self.prefix], dtype=enc.input_ids.dtype)], dim=1)
        if ids.shape[1] > MAX_INPUT:
            raise ValueError('Input exceeds capacity; no truncation')
        expected = sum(int(g.prod()) for g in enc.image_grid_thw) // 4 if images else 0
        if int((ids == self.pad).sum()) != expected:
            raise ValueError('Image token count mismatch')
        device = self.model.get_input_embeddings().weight.device
        kwargs = dict(input_ids=ids.to(device), attention_mask=torch.ones_like(ids).to(device), logits_to_keep=1)
        if images:
            kwargs.update(pixel_values=enc.pixel_values.to(device, dtype=self.model.dtype),
                          image_grid_thw=enc.image_grid_thw.to(device))
        with torch.inference_mode():
            out = self.model(**kwargs)
        logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        raw = [float(logp[i]) for i in self.letters]
        return dict(raw=raw, normalized=rc.renormalize(raw), tokens=int(ids.shape[1]), image_tokens=expected)


def gate(out, reader):
    """Technical checks only (no benchmark accuracy): tokenizer ids equal the 7B ones, repeat is stable,
    frames enter, the plain-text path equals the processor path without images, a stated fact is preferred."""
    from transformers import AutoTokenizer
    t7 = AutoTokenizer.from_pretrained(MODEL_7B, local_files_only=True)
    p7, l7 = rc.letter_token_ids(lambda s: t7.encode(s, add_special_tokens=False))
    uid = read(out / 'cohort.json')[0]
    case = out / 'cases' / uid
    final = read(case / 'arms' / 'question_only.json')['final_input']
    frames = read(case / 'frames.json')
    imgs = reader.images(frames)
    a = reader.letters_of(final, frames, imgs)
    b = reader.letters_of(final, frames, imgs)
    plain = reader.letters_of(final, frames, [])
    synthetic = dict(head=final['head'], prompts=[
        'The video shows: C opens the red door, then C walks outside.\n\n###\n\n Questions: What does c open? \n'
        ' Options: \n A: a window \n B: the red door \n C: a drawer \n D: a box \n E: a bottle \n\n###\n\n'
        " The prediction, explanation, confidence is (please response in the format of 'prediction: \n"
        " explanation: \n confidence: \n '):"])
    s = reader.letters_of(synthetic, [], [])
    checks = dict(same_letter_ids_as_7b=(p7, l7) == (reader.prefix, reader.letters),
                  repeat_stable=max(abs(x - y) for x, y in zip(a['raw'], b['raw'])) < 0.05,
                  frames_entered=a['image_tokens'] > 0 and a['tokens'] > plain['tokens'],
                  synthetic_fact_preferred=rc.argmax(s['normalized']) == 1,
                  finite=all(abs(x) < 1e4 for x in a['raw'] + s['raw']))
    value = dict(at=now(), passed=all(checks.values()), checks=checks, question_id=uid, frames=a, repeat=b,
                 plain=plain, synthetic=s, benchmark_accuracy_used=False)
    write(out / 'shards' / 's0' / 'gate.json', value)
    if not value['passed']:
        raise RuntimeError('32B gate failed')


def work(out):
    clean.verify(out)
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    t0 = time.monotonic()
    reader = Reader32()
    torch = reader.torch
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), load_seconds=time.monotonic() - t0,
                                      device_map={k: str(v) for k, v in reader.model.hf_device_map.items()}))
    gate(out, reader)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        finals = {t: read(case / 'arms' / f'{f}.json')['final_input'] for t, f in TEXT_FILES.items()}
        frames = read(case / 'frames.json')
        imgs = reader.images(frames)
        value = dict(question_id=uid)
        s = time.monotonic()
        for arm in ARMS:
            t, with_frames = arm.split('+')[0], arm.endswith('+F')
            value[arm] = reader.letters_of(finals[t], frames, imgs if with_frames else [])
        value.update(seconds=time.monotonic() - s, complete=True, at=now(),
                     peak_allocated_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())])
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids),
                                         pid=os.getpid()))


def supervise(out, gpus):
    from script.gpu_queue import acquire
    clean.verify(out)
    control = out / 'control'
    if control.exists():
        raise ValueError('Already launched; do not restart')
    control.mkdir(parents=True)
    update = lambda state, **v: write(control / 'queue_status.json', dict(at=now(), state=state,
                                                                          controller_pid=os.getpid(), **v))
    write(control / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, lease_mib=LEASE_MIB, gpus=gpus))
    progress_path = out / 'shards' / 's0' / 'progress.json'
    try:
        from contextlib import ExitStack
        with ExitStack() as stack:
            leases = []
            for n in range(GPU_COUNT):
                rest = [g for g in gpus if g not in {str(x['index']) for x in leases}]
                policy = dict(preference=rest, minimum_free_mib=LEASE_MIB, stable_observations=3)
                update('waiting_for_gpu', step=f'lease {n + 1}/{GPU_COUNT}', held=leases)
                lease, _ = stack.enter_context(acquire(policy, lambda x, n=n: update(
                    'waiting_for_gpu', step=f'lease {n + 1}/{GPU_COUNT}', held=leases, **x)))
                leases.append(lease)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(x['uuid'] for x in leases),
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


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    seven = {}
    for u in results:
        seven[u] = read(next(iter(FRAME_CLEAN.glob(f'shards/s*/runs/{u}/scores.json'))))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        p32 = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        p7 = {a: {u: rc.argmax(seven[u][SEVEN_B[a]]['normalized']) for u in ids} for a in ARMS}
        value['correct_32b'] = {a: {g: sum(p32[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        value['correct_7b'] = {a: {g: sum(p7[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        comps = [('1_32b_vs_7b', a, p32[a], p7[a]) for a in ARMS]
        comps += [('2_frames_32b', 'full+F vs qonly+F', p32['full+F'], p32['qonly+F']),
                  ('2_frames_32b', 'qonly+F vs full', p32['qonly+F'], p32['full']),
                  ('2_frames_32b', 'full+F vs full', p32['full+F'], p32['full'])]
        value['comparisons'] = []
        for group, name, a, b in comps:
            r = {g: paired(a, b, us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(group=group, name=name, helps_on_rest=helps(r['rest']), **r))
    if results:
        rs = list(results.values())
        value['mean_seconds'] = sum(r['seconds'] for r in rs) / len(rs)
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in ARMS}
        value['argmax_agreement_with_7b'] = {a: sum(rc.argmax(results[u][a]['normalized']) ==
                                                    rc.argmax(seven[u][SEVEN_B[a]]['normalized']) for u in results)
                                             for a in ARMS}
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
