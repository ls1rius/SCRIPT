"""Qwen-LaViLa: Qwen2.5-VL-7B captions on LaViLa's grid (one frame per second, one sentence per second).

Same 180 seconds as the LaViLa captions of each clip; the captioner sees only one frame and never the
question or options. Per question it writes:
  captions.json     raw generations, one per second
  qfull_input.json  all Qwen rows (chronological) through the unchanged reader input builder
  qkept_input.json  Qwen rows at exactly the seconds covered by the Q4+ kept rows (kept_time), one row
                    per second: the Q4+ selection with Qwen text instead of LaViLa text
  scores.json       letter scores of kept_time (LaViLa, reproduction control), qkept and qfull

These pools feed R+ (scheme R 0-9 scoring, 60% budget) through run_rewrite_score_probe.py --qcap-roots.

  prepare --out DIR      CPU
  supervise --out DIR --shard i --shards n --gpu 0123
  report --out DIR       CPU (gold only here)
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
from script_core.q4_reader_replay import atomic_write as write, reader_input

read, sha, now = base.read, base.sha, base.now
VERSION = 'QL-qwen-lavila-1s1f-v1'
ENTRY = 'script/run_qwen_lavila.py'
WORK = Path('/mnt/ssd2/hli/work/workdirs/VideoAgent')
REPLAY = WORK / 'Q4-reader-replay-500-20261112-r1'
FRAME_PROBE = WORK / 'frame-probe-A-500-20261113-r1'
FRAMES = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema_frames')
SECONDS = 180
FRAME_HEIGHT = 364
BATCH = 30
MAX_NEW_TOKENS = 48
PROMPT = ('This image is one frame of a first-person (egocentric) video recorded by the camera wearer, who is called C.\n'
          'Write ONE short sentence in the style of Ego4D narrations describing what C is doing at this moment, '
          'for example "C picks up a knife from the table." or "C cuts the onion with a knife." '
          'If C does nothing visible but another person acts, describe that person, for example "A man opens the door."\n'
          'Name the visible objects. Present tense. Output only the sentence.')


def frame_size(width, height):
    w = max(28, round(width * FRAME_HEIGHT / height / 28) * 28)
    return w, FRAME_HEIGHT


def clean(text):
    line = next((x.strip() for x in text.splitlines() if x.strip()), '')
    line = line.strip().strip('"').strip("'").strip()
    for tag in ('#C ', '#O ', '#c '):
        if line.startswith(tag):
            line = line[len(tag):].strip()
    return line


def rows_of(captions):
    """captions: {second: text}. Empty generations are skipped and counted."""
    rows = [dict(source_id=f'Q{t}', text=captions[t], intervals=[[t, t + 1]], source_text=captions[t], body_offset=0)
            for t in sorted(captions) if captions[t]]
    return rows


def kept_seconds(kept_rows):
    return sorted({t for r in kept_rows for a, b in r['intervals'] for t in range(a, b) if 0 <= t < SECONDS})


# ---------------------------------------------------------------- prepare

def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    base.verify(REPLAY)
    ids = read(FRAME_PROBE / 'cohort.json')
    out.mkdir(parents=True)
    for uid in ids:
        src, case = REPLAY / 'cases' / uid, out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        original_path = Path(read(src / 'binding.json')['parent_case']) / 'original_qa.json'
        original = read(original_path)
        for arm in ('kept_time', 'question_only', 'full180_time'):
            a = read(src / 'arms' / f'{arm}.json')
            if reader_input(original, a['rows']) != a['final_input']:
                raise ValueError(f'{uid}: {arm} cannot be rebuilt')
            shutil.copyfile(src / 'arms' / f'{arm}.json', case / 'arms' / f'{arm}.json')
        shutil.copyfile(src / 'question.json', case / 'question.json')
        shutil.copyfile(original_path, case / 'original_qa.json')
        missing = [t for t in range(SECONDS) if not (FRAMES / uid / f'{t}.jpg').exists()]
        if missing:
            raise ValueError(f'{uid}: {len(missing)} frames missing')
    write(out / 'cohort.json', ids)
    for name in ('cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(FRAME_PROBE / name, out / name)
    cfg = read(REPLAY / 'qa_config.json')
    cfg['models'].update(cuda_allocator_limit_mib=base.POOL_MIB, cuda_physical_pool_mib=base.POOL_MIB)
    write(out / 'qa_config.json', cfg)
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, planned=len(ids), parent=str(REPLAY),
        captioner=dict(model=cfg['models']['vlm'], frames='one cached frame per second, seconds 0-179 (LaViLa grid)',
                       frame_height=FRAME_HEIGHT, batch=BATCH, max_new_tokens=MAX_NEW_TOKENS, decoding='greedy',
                       prompt=PROMPT, sees_question_or_options=False,
                       postprocess='first non-empty line, surrounding quotes and a leading #C/#O tag removed; '
                                   'empty generations dropped and counted; no merging of identical text'),
        pools=dict(qfull='all Qwen rows', qkept='Qwen rows at the seconds of the Q4+ kept_time rows, one per second'),
        scoring='renormalized log-probs of A..E after "prediction:" (same letter scorer)',
        cautions=['one frame cannot show motion; LaViLa captions come from short clips',
                  'Q4+ selection was made on LaViLa text; qkept reuses its seconds',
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

class Captioner:
    def __init__(self, model, processor, torch):
        self.model, self.processor, self.torch = model, processor, torch
        self.processor.tokenizer.padding_side = 'left'
        self.eos = {processor.tokenizer.eos_token_id, processor.tokenizer.convert_tokens_to_ids('<|im_end|>')}

    def batch(self, uid, seconds):
        from PIL import Image
        texts, images, hashes = [], [], []
        content = [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]
        prompt = self.processor.apply_chat_template([dict(role='user', content=content)], tokenize=False,
                                                    add_generation_prompt=True)
        for t in seconds:
            path = FRAMES / uid / f'{t}.jpg'
            hashes.append(sha(path))
            with Image.open(path) as im:
                images.append(im.convert('RGB').resize(frame_size(*im.size), Image.Resampling.LANCZOS))
            texts.append(prompt)
        enc = self.processor(text=texts, images=images, padding=True, return_tensors='pt').to(self.model.device)
        with self.torch.inference_mode():
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW_TOKENS)
        new = gen[:, enc.input_ids.shape[1]:].tolist()
        pad = self.processor.tokenizer.pad_token_id
        return [dict(second=t, raw=self.processor.tokenizer.decode(row, skip_special_tokens=True),
                     finished=any(x in self.eos for x in row), output_tokens=sum(1 for x in row if x != pad),
                     frame_sha256=h) for t, row, h in zip(seconds, new, hashes)]

    def clip(self, uid):
        out = []
        for i in range(0, SECONDS, BATCH):
            out += self.batch(uid, list(range(i, min(SECONDS, i + BATCH))))
        return out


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
    model, processor = backend.load('vlm')
    captioner = Captioner(model, processor, torch)
    mine = ids[shard::shards]
    for index, uid in enumerate(mine):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
              planned=len(mine), stage_started_unix=time.time(), hard_allowance_seconds=1200, pid=os.getpid()))
        case = out / 'cases' / uid
        t0 = time.monotonic()
        generated = captioner.clip(uid)
        sync()
        caption_seconds = time.monotonic() - t0
        captions = {g['second']: clean(g['raw']) for g in generated}
        counts = dict(empty=sum(not v for v in captions.values()), unfinished=sum(not g['finished'] for g in generated),
                      distinct=len(set(captions.values())))
        if index == 0:
            passed = counts['empty'] <= SECONDS // 10 and counts['unfinished'] <= SECONDS // 10 and counts['distinct'] >= 20
            write(folder / 'caption_gate.json', dict(at=now(), passed=passed, counts=counts, question_id=uid,
                  sample=[captions[t] for t in range(0, SECONDS, 15)], benchmark_accuracy_used=False))
            if not passed:
                raise RuntimeError('Caption gate failed: ' + json.dumps(counts))
        original = read(case / 'original_qa.json')
        qfull = rows_of(captions)
        seconds = set(kept_seconds(read(case / 'arms' / 'kept_time.json')['rows']))
        qkept = [r for r in qfull if r['intervals'][0][0] in seconds]
        finals = dict(qfull=reader_input(original, qfull), qkept=reader_input(original, qkept))
        t1 = time.monotonic()
        value = dict(question_id=uid, kept_time=scorer.letters_of(read(case / 'arms' / 'kept_time.json')['final_input']),
                     qkept=scorer.letters_of(finals['qkept']), qfull=scorer.letters_of(finals['qfull']))
        sync()
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'captions.json', dict(generated=generated, captions=captions, counts=counts))
        for name, rows in (('qfull', qfull), ('qkept', qkept)):
            write(dest / f'{name}_input.json', dict(arm=name, rows=rows, final_input=finals[name]))
        value.update(rows=dict(qfull=len(qfull), qkept=len(qkept), kept_seconds=len(seconds)), counts=counts,
                     caption_seconds=caption_seconds, scoring_seconds=time.monotonic() - t1, complete=True, at=now())
        write(dest / 'scores.json', value)
        print(json.dumps(dict(shard=shard, completed=index + 1, id=uid, caption_seconds=round(caption_seconds, 1),
                              **counts)), flush=True)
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
    for f in out.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        results[r['question_id']] = r
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if results:
        gold, cohorts = read(out / 'evaluation_only.json'), read(out / 'cohorts.json')
        done = [u for u in ids if u in results]
        groups = dict(all=done, dev=[u for u in cohorts['dev'] if u in results], rest=[u for u in cohorts['rest'] if u in results])
        pred = {a: {u: fp.argmax(results[u][a]['normalized']) for u in done} for a in ('kept_time', 'qkept', 'qfull')}
        value['correct'] = {a: {g: sum(p[u] == int(gold[u]) for u in us) for g, us in groups.items()} for a, p in pred.items()}
        value['paired'] = {f'{a}__vs__kept_time': {g: fp.compare(pred[a], pred['kept_time'], us, gold)
                                                   for g, us in groups.items()} for a in ('qkept', 'qfull')}
        mean = lambda xs: sum(xs) / len(xs)
        value['mean'] = dict(caption_seconds=mean([results[u]['caption_seconds'] for u in done]),
                             qfull_rows=mean([results[u]['rows']['qfull'] for u in done]),
                             qkept_rows=mean([results[u]['rows']['qkept'] for u in done]),
                             empty=mean([results[u]['counts']['empty'] for u in done]),
                             distinct=mean([results[u]['counts']['distinct'] for u in done]),
                             tokens={a: mean([results[u][a]['tokens'] for u in done]) for a in pred})
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'report'):
        sub.add_parser(name).add_argument('--out', type=Path, required=True)
    w = sub.add_parser('work')
    w.add_argument('--out', type=Path, required=True)
    w.add_argument('--shard', type=int, required=True); w.add_argument('--shards', type=int, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True)
    v.add_argument('--shard', type=int, default=0); v.add_argument('--shards', type=int, default=1)
    v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(a.out), indent=1))
    elif a.cmd == 'work':
        work(a.out, a.shard, a.shards)
    elif a.cmd == 'supervise':
        supervise(a.out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(a.out), indent=1))


if __name__ == '__main__':
    main()
