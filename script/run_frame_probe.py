"""Plan A probe on 500 questions: caption reader with and without uniformly sampled frames.

Scores only (letter log-probs after the reader prefix); the inherited reader
functional gate and calibration scoring gate run first, then a frame gate.
Policies and thresholds are fixed in script_core/frame_probe.py.

  prepare   CPU. Freezes inputs from the calibration root and hashes the frames used.
  verify    CPU. Re-hash frozen files.
  supervise One GPU lease (explicit --gpu), runs `work`.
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
from script_core import frame_probe as fp
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_probe.py'
FRAMES = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema_frames')
QUESTION_ALLOWANCE = 600


def prepare(out, parent):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(parent / 'report.json').get('complete'):
        raise ValueError('Calibration root is not complete')
    base.verify(parent)
    ids = read(parent / 'cohort.json')
    out.mkdir(parents=True)
    times = fp.frame_times()
    for uid in ids:
        source, case = parent / 'cases' / uid, out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        shutil.copyfile(source / 'question.json', case / 'question.json')
        for arm in calib.SOURCE_ARMS:
            shutil.copyfile(source / 'arms' / (arm + '.json'), case / 'arms' / (arm + '.json'))
        frames = [dict(time=t, path=str(FRAMES / uid / f'{t}.jpg'), sha256=sha(FRAMES / uid / f'{t}.jpg')) for t in times]
        write(case / 'frames.json', frames)
        write(case / 'binding.json', dict(parent=str(parent), parent_files={
            str(p): sha(p) for p in [source / 'question.json'] + [source / 'arms' / (a + '.json') for a in calib.SOURCE_ARMS]}))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(parent / name, out / name)
    write(out / 'experiment.json', dict(
        version=fp.VERSION, created_at=now(), planned=len(ids), parent=str(parent),
        frames=dict(count=fp.FRAME_COUNT, times=times, height=fp.FRAME_HEIGHT, source=str(FRAMES), note=fp.FRAME_NOTE),
        inputs=dict(text='archived SCRIPT reader input (kept_time), unchanged',
                    text_frames='same reader head; user turn = frame note + labeled frames + unchanged reader prompt',
                    frames_only='question_only reader prompt with the same frames (no captions)'),
        scoring='log-probs of " A".." E" after "prediction:"; renormalized over five letters (same as reader-calibration-v1)',
        policies='text_frames, frames_only, selective(t), selective_top2(t); t in %s chosen on Dev-300 only, reported on Rest-200' % (fp.THRESHOLDS,),
        success_criterion='On Rest-200 the selected policy beats text by >= 4 questions (2pp) with exact McNemar p < .05',
        evaluation_scope='Public labeled questions; diagnostic, not an unseen holdout.',
        failure_policy='No automatic retry. Errors stop the run and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for source in files + [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids)))
    return dict(out=str(out), questions=len(ids), frames_per_question=len(times))


class FrameScorer:
    def __init__(self, scorer, processor):
        self.s, self.processor = scorer, processor
        self.pad = scorer.qa.tokenizer.convert_tokens_to_ids('<|image_pad|>')

    def images(self, frames):
        from PIL import Image
        out = []
        for f in frames:
            if sha(f['path']) != f['sha256']:
                raise ValueError('Frame changed: ' + f['path'])
            with Image.open(f['path']) as im:
                out.append(im.convert('RGB').resize(fp.frame_size(*im.size), Image.Resampling.LANCZOS))
        return out

    def encode(self, final, frames, images):
        content = []
        if images:
            content.append({'type': 'text', 'text': fp.FRAME_NOTE.format(n=len(images))})
            for f in frames:
                content += [{'type': 'text', 'text': f"Frame at {f['time']}s:"}, {'type': 'image'}]
        content.append({'type': 'text', 'text': final['prompts'][0]})
        messages = [dict(role='system', content=final['head']), dict(role='user', content=content)]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.processor(text=[text], images=images or None, return_tensors='pt')

    def letters(self, final, frames, images):
        torch, model = self.s.torch, self.s.qa.model
        enc = self.encode(final, frames, images)
        ids = torch.cat([enc.input_ids, torch.tensor([self.s.prefix], dtype=enc.input_ids.dtype)], dim=1)
        if ids.shape[1] > self.s.limit:
            raise ValueError('Input exceeds configured capacity; no truncation')
        expected = sum(int(g.prod()) for g in enc.image_grid_thw) // 4 if images else 0
        if int((ids == self.pad).sum()) != expected:
            raise ValueError('Image token count mismatch')
        kwargs = dict(input_ids=ids.to(model.device), attention_mask=torch.ones_like(ids).to(model.device), logits_to_keep=1)
        if images:
            kwargs.update(pixel_values=enc.pixel_values.to(model.device, dtype=model.dtype),
                          image_grid_thw=enc.image_grid_thw.to(model.device))
        with torch.inference_mode():
            out = model(**kwargs)
        logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        raw = [float(logp[i]) for i in self.s.letters]
        return dict(raw=raw, normalized=calib.rc.renormalize(raw), tokens=int(ids.shape[1]), image_tokens=expected)


def frame_gate(out, scorer, frame_scorer):
    """Text through the processor path must reproduce the text-only tokens/scores exactly; frames must enter."""
    uid = read(out / 'cohort.json')[0]
    case = out / 'cases' / uid
    final = read(case / 'arms' / 'kept_time.json')['final_input']
    frames = read(case / 'frames.json')
    plain = scorer.letters_of(final)
    via_processor = frame_scorer.letters(final, frames, [])
    with_frames = frame_scorer.letters(final, frames, frame_scorer.images(frames))
    checks = dict(
        processor_path_same_tokens=via_processor['tokens'] == plain['tokens'],
        processor_path_same_scores=max(abs(a - b) for a, b in zip(via_processor['raw'], plain['raw'])) < 1e-3,
        frames_entered=with_frames['image_tokens'] > 0 and with_frames['tokens'] > plain['tokens'],
        finite=all(abs(x) < 1e4 for x in with_frames['raw']))
    value = dict(at=now(), passed=all(checks.values()), checks=checks, question_id=uid, plain=plain,
                 via_processor=via_processor, with_frames=with_frames, benchmark_accuracy_used=False)
    write(out / 'validation' / 'frame_gate.json', value)
    if not value['passed']:
        raise RuntimeError('Frame gate failed')


def work(out):
    base.verify(out)
    if (out / 'runs').exists():
        raise RuntimeError('Fresh worker refuses to repeat or skip already attempted questions')
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'qa_config.json')
    began = time.monotonic()
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024**2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    details = backend.call('prepare_vlm', {})
    torch.cuda.synchronize()
    write(out / 'setup.json', dict(at=now(), model_load_and_pool_seconds=time.monotonic() - began, details=details,
          physical_pool=status(), model=cfg['models']['vlm'], pid=os.getpid(), torch_version=torch.__version__))
    base.functional_gate(out, backend, torch.cuda.synchronize)
    scorer = calib.Scorer(backend, torch)
    calib.scoring_gate(out, scorer)
    _, processor = backend.load('vlm')
    frame_scorer = FrameScorer(scorer, processor)
    frame_gate(out, scorer, frame_scorer)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, question_number=index + 1,
              completed=index, planned=len(ids), stage_started_unix=time.time(),
              hard_allowance_seconds=QUESTION_ALLOWANCE, pid=os.getpid()))
        case = out / 'cases' / uid
        finals = {a: read(case / 'arms' / (a + '.json'))['final_input'] for a in calib.SOURCE_ARMS}
        frames = read(case / 'frames.json')
        images = frame_scorer.images(frames)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        value = dict(question_id=uid, text=scorer.letters_of(finals['kept_time']),
                     text_frames=frame_scorer.letters(finals['kept_time'], frames, images),
                     frames_only=frame_scorer.letters(finals['question_only'], frames, images))
        torch.cuda.synchronize()
        value.update(seconds=time.monotonic() - t0, complete=True, at=now(), peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write(out / 'runs' / uid / 'scores.json', value)
        print(json.dumps(dict(at=now(), completed=index + 1, id=uid)), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(out):
    ids, cohorts = read(out / 'cohort.json'), read(out / 'cohorts.json')
    scores, seconds, tokens = {}, [], {}
    for uid in ids:
        path = out / 'runs' / uid / 'scores.json'
        if path.exists():
            s = read(path)
            scores[uid] = {k: s[k]['normalized'] for k in ('text', 'text_frames', 'frames_only')}
            seconds.append(s['seconds'])
            for k in ('text', 'text_frames', 'frames_only'):
                tokens.setdefault(k, []).append(s[k]['tokens'])
    complete = len(scores) == len(ids)
    value = dict(updated_at=now(), planned=len(ids), completed=len(scores), complete=complete)
    if complete:
        value.update(fp.evaluate(scores, read(out / 'evaluation_only.json'), cohorts['dev'], cohorts['rest']))
        value['mean_seconds_per_question'] = sum(seconds) / len(seconds)
        value['mean_input_tokens'] = {k: sum(v) / len(v) for k, v in tokens.items()}
        value['criterion'] = read(out / 'experiment.json')['success_criterion']
    write(out / 'report.json', value)
    return dict(complete=complete, completed=len(scores))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--parent', type=Path, default=ROOT / 'workdirs/reader-calibration-500-20261113-r1')
    a.add_argument('--gpu', choices=['0', '1', '2', '3'])
    x = a.parse_args()
    out = x.out.resolve()
    if x.command == 'prepare':
        value = prepare(out, x.parent.resolve())
    elif x.command == 'verify':
        base.verify(out)
        value = dict(verified=True)
    elif x.command == 'report':
        value = report(out)
    elif x.command == 'supervise':
        if x.gpu is None:
            a.error('supervise needs an explicit --gpu')
        value = base.supervise(out, x.gpu, entry=ENTRY, summarize=report)
    else:
        value = work(out)
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
