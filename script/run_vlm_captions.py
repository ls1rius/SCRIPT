"""Plan C on 500 questions: Qwen2.5-VL-7B writes its own question-agnostic narrations of each clip.

Then the same letter-scoring reader as the frame probe reads them:
  text         archived SCRIPT reader input (kept_time, LaViLa), reproduction control
  qcap         all generated narrations of the clip through the unchanged reader input builder
  qcap_frames  qcap with the same 16 uniform frames the frame probe used
Comparisons with text_frames / frames_only reuse the frame-probe scores of the same scorer.

  prepare   CPU. One shard of the cohort; freezes inputs and hashes every frame used.
  verify    CPU. Re-hash frozen files.
  supervise One GPU lease (explicit --gpu), runs `work`.
  report    CPU. One or more shard roots; gold labels are read only here.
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
from script_core import vlm_captions as vc
from script_core import frame_probe as fp
from script_core import q4_reader_replay as parent_core
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_vlm_captions.py'
FRAMES = probe.FRAMES
WORK = ROOT / 'workdirs'
FRAME_PROBE = WORK / 'frame-probe-A-500-20261113-r1'
READER_REPLAY = WORK / 'Q4-reader-replay-500-20261112-r1'
NARRATION = WORK / 'Q4-narration-replay-399-20261112-r1'
QUESTION_ALLOWANCE = 900
ALLOCATOR_MIB = 30720
ADMISSION_MIB = 32768
ARMS = ('text', 'qcap', 'qcap_frames')


def prepare(out, shard, shards):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(FRAME_PROBE / 'report.json').get('complete'):
        raise ValueError('Frame probe root is not complete')
    base.verify(FRAME_PROBE)
    all_ids = read(FRAME_PROBE / 'cohort.json')
    ids = all_ids[shard::shards]
    out.mkdir(parents=True)
    groups = vc.windows()
    for uid in ids:
        source, case = FRAME_PROBE / 'cases' / uid, out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        for name in ('question.json', 'frames.json'):
            shutil.copyfile(source / name, case / name)
        for arm in ('kept_time', 'question_only'):
            shutil.copyfile(source / 'arms' / (arm + '.json'), case / 'arms' / (arm + '.json'))
        original_path = Path(read(READER_REPLAY / 'cases' / uid / 'binding.json')['parent_case']) / 'original_qa.json'
        original = read(original_path)
        kept = read(source / 'arms' / 'kept_time.json')
        if parent_core.reader_input(original, kept['rows']) != kept['final_input']:
            raise ValueError('Reader input cannot be rebuilt from original_qa: ' + uid)
        shutil.copyfile(original_path, case / 'original_qa.json')
        write(case / 'caption_frames.json', [[dict(time=t, path=str(FRAMES / uid / f'{t}.jpg'),
                                               sha256=sha(FRAMES / uid / f'{t}.jpg')) for t in g] for g in groups])
        write(case / 'binding.json', dict(parent=str(FRAME_PROBE), parent_files={
            str(p): sha(p) for p in [source / 'question.json', source / 'frames.json', original_path]
            + [source / 'arms' / (a + '.json') for a in ('kept_time', 'question_only')]}))
    cfg = read(FRAME_PROBE / 'qa_config.json')
    cfg['models']['cuda_allocator_limit_mib'] = ALLOCATOR_MIB
    cfg['models']['cuda_physical_pool_mib'] = ALLOCATOR_MIB
    write(out / 'qa_config.json', cfg)
    write(out / 'cohort.json', ids)
    cohorts = read(FRAME_PROBE / 'cohorts.json')
    write(out / 'cohorts.json', {k: [u for u in v if u in set(ids)] for k, v in cohorts.items()})
    gold = read(FRAME_PROBE / 'evaluation_only.json')
    write(out / 'evaluation_only.json', {u: gold[u] for u in ids})
    write(out / 'experiment.json', dict(
        version=vc.VERSION, created_at=now(), planned=len(ids), shard=shard, shards=shards, cohort_size=len(all_ids),
        parent=str(FRAME_PROBE),
        captioner=dict(model=cfg['models']['vlm'], window_seconds=vc.WINDOW_SECONDS, frame_step=vc.FRAME_STEP,
                       windows=groups, frame_height=vc.FRAME_HEIGHT, batch_windows=vc.BATCH_WINDOWS,
                       max_new_tokens=vc.MAX_NEW_TOKENS, decoding='greedy', prompt=vc.PROMPT,
                       sees_question_or_options=False),
        arms=dict(text='archived SCRIPT reader input (kept_time, LaViLa), unchanged; reproduction control',
                  qcap='all generated narration lines, chronological, unchanged SCRIPT reader input builder',
                  qcap_frames='qcap reader input with the 16 uniform frames of the frame probe before it'),
        scoring='same as frame-probe-A-v1: renormalized log-probs of A..E after "prediction:"',
        comparisons='text 313, frames_only 342, text_frames 349 (frame probe, same scorer); human_both on the 399 narration questions (generated answers)',
        success_criterion='qcap beats text on Rest-200 by >= 4 questions with exact McNemar p < .05 (primary); '
                          'qcap_frames vs frames_only on Rest-200 reported (secondary)',
        evaluation_scope='Public labeled questions; diagnostic, not an unseen holdout.',
        resources=dict(allocator_mib=ALLOCATOR_MIB, admission_mib=ADMISSION_MIB),
        failure_policy='No automatic retry. Errors stop the run and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for source in files + [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids)))
    return dict(out=str(out), questions=len(ids), windows=len(groups))


class Captioner:
    def __init__(self, model, processor, torch):
        self.model, self.processor, self.torch = model, processor, torch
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
        texts, images = [], []
        for frames in groups:
            content = []
            for f in frames:
                content += [{'type': 'text', 'text': f"Frame at {f['time']}s:"}, {'type': 'image'}]
            content.append({'type': 'text', 'text': vc.PROMPT})
            texts.append(self.processor.apply_chat_template([dict(role='user', content=content)],
                                                            tokenize=False, add_generation_prompt=True))
            images += self.images(frames)
        enc = self.processor(text=texts, images=images, padding=True, return_tensors='pt').to(self.model.device)
        with self.torch.inference_mode():
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=vc.MAX_NEW_TOKENS)
        new = gen[:, enc.input_ids.shape[1]:]
        eos = {self.processor.tokenizer.eos_token_id, self.processor.tokenizer.convert_tokens_to_ids('<|im_end|>')}
        results = []
        for i, row in enumerate(new.tolist()):
            ended = any(t in eos for t in row)
            text = self.processor.tokenizer.decode(row, skip_special_tokens=True)
            results.append(dict(text=text, input_tokens=int(enc.attention_mask[i].sum()),
                                output_tokens=sum(1 for t in row if t != self.processor.tokenizer.pad_token_id),
                                finished=ended))
        return results

    def clip(self, groups):
        out = []
        for i in range(0, len(groups), vc.BATCH_WINDOWS):
            out += self.batch(groups[i:i + vc.BATCH_WINDOWS])
        return out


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
    model, processor = backend.load('vlm')
    frame_scorer = probe.FrameScorer(scorer, processor)
    probe.frame_gate(out, scorer, frame_scorer)
    captioner = Captioner(model, processor, torch)
    limit = int(cfg['models']['max_input_tokens'])
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, question_number=index + 1,
              completed=index, planned=len(ids), stage_started_unix=time.time(),
              hard_allowance_seconds=QUESTION_ALLOWANCE, pid=os.getpid()))
        case = out / 'cases' / uid
        groups = read(case / 'caption_frames.json')
        torch.cuda.synchronize()
        t0 = time.monotonic()
        generated = captioner.clip(groups)
        torch.cuda.synchronize()
        caption_seconds = time.monotonic() - t0
        rows, counts = vc.rows_of([([f['time'] for f in g], x['text']) for g, x in zip(groups, generated)])
        if index == 0 and (counts['empty_windows'] > len(groups) // 2 or counts['parsed'] < counts['lines'] / 2):
            write(out / 'validation' / 'caption_gate.json', dict(at=now(), passed=False, counts=counts, generated=generated))
            raise RuntimeError('Caption gate failed on the first clip: ' + json.dumps(counts))
        if not rows:
            raise RuntimeError('No narration lines for ' + uid)
        vc.check_rows(rows)
        original = read(case / 'original_qa.json')
        final = parent_core.reader_input(original, rows)
        kept = read(case / 'arms' / 'kept_time.json')['final_input']
        frames = read(case / 'frames.json')
        images = frame_scorer.images(frames)
        torch.cuda.synchronize()
        t1 = time.monotonic()
        value = dict(question_id=uid, text=scorer.letters_of(kept), qcap=scorer.letters_of(final),
                     qcap_frames=frame_scorer.letters(final, frames, images))
        torch.cuda.synchronize()
        if value['qcap_frames']['tokens'] > limit:
            raise ValueError('Capacity exceeded')
        value.update(caption_seconds=caption_seconds, scoring_seconds=time.monotonic() - t1, rows=len(rows),
                     counts=counts, complete=True, at=now(), peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write(out / 'runs' / uid / 'captions.json', dict(windows=groups, generated=generated, rows=rows, counts=counts))
        write(out / 'runs' / uid / 'qcap_input.json', dict(arm='qcap', rows=rows, final_input=final))
        write(out / 'runs' / uid / 'scores.json', value)
        if index == 0:
            write(out / 'validation' / 'caption_gate.json', dict(at=now(), passed=True, counts=counts, question_id=uid,
                  generated=generated, benchmark_accuracy_used=False))
        print(json.dumps(dict(at=now(), completed=index + 1, id=uid, rows=len(rows), caption_seconds=round(caption_seconds, 1))),
              flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def collect(roots):
    scores, meta, planned, seen = {}, {}, [], set()
    for out in roots:
        for uid in read(out / 'cohort.json'):
            if uid in seen:
                raise ValueError('Question in two shards: ' + uid)
            seen.add(uid)
            planned.append(uid)
            path = out / 'runs' / uid / 'scores.json'
            if path.exists():
                s = read(path)
                scores[uid] = {a: s[a]['normalized'] for a in ARMS}
                meta[uid] = dict(rows=s['rows'], caption_seconds=s['caption_seconds'], scoring_seconds=s['scoring_seconds'],
                                 counts=s['counts'], tokens={a: s[a]['tokens'] for a in ARMS})
    return scores, meta, planned


def report(*roots):
    roots = [Path(r) for r in roots]
    scores, meta, planned = collect(roots)
    complete = len(scores) == len(planned)
    value = dict(updated_at=now(), version=vc.VERSION, planned=len(planned), completed=len(scores), complete=complete,
                 merged_from=[str(r) for r in roots])
    if complete:
        gold = read(FRAME_PROBE / 'evaluation_only.json')
        cohorts = read(FRAME_PROBE / 'cohorts.json')
        if set(planned) != set(gold):
            value['note'] = 'Partial cohort (single shard); dev/rest restricted to these questions'
        ids = [u for u in read(FRAME_PROBE / 'cohort.json') if u in scores]
        dev, rest = [u for u in cohorts['dev'] if u in scores], [u for u in cohorts['rest'] if u in scores]
        pred = {a: {u: fp.argmax(scores[u][a]) for u in ids} for a in ARMS}
        for k in ('text_frames', 'frames_only'):
            pred[k] = {u: fp.argmax(read(FRAME_PROBE / 'runs' / u / 'scores.json')[k]['normalized']) for u in ids}
        reproduced = sum(pred['text'][u] == fp.argmax(read(FRAME_PROBE / 'runs' / u / 'scores.json')['text']['normalized'])
                         for u in ids)
        value['text_reproduces_frame_probe'] = dict(same=reproduced, compared=len(ids))
        value['correct'] = {a: dict(all=sum(p[u] == int(gold[u]) for u in ids), dev=sum(p[u] == int(gold[u]) for u in dev),
                                    rest=sum(p[u] == int(gold[u]) for u in rest)) for a, p in pred.items()}
        pairs = [('qcap', 'text'), ('qcap_frames', 'text'), ('qcap_frames', 'frames_only'),
                 ('qcap_frames', 'text_frames'), ('qcap', 'frames_only'), ('qcap_frames', 'qcap')]
        value['paired'] = {f'{a}__vs__{b}': dict(all=fp.compare(pred[a], pred[b], ids, gold),
                           dev=fp.compare(pred[a], pred[b], dev, gold), rest=fp.compare(pred[a], pred[b], rest, gold))
                           for a, b in pairs}
        human_ids = [u for u in read(NARRATION / 'cohort.json') if u in scores]
        if human_ids:
            human = {u: int(read(NARRATION / 'runs' / u / 'human_both.json')['selected_option']) for u in human_ids}
            full = {u: int(read(NARRATION / 'runs' / u / 'full180_time.json')['selected_option']) for u in human_ids}
            value['narration_subset'] = dict(
                n=len(human_ids), note='human_both and full180_time are generated answers of the narration replay; '
                                       'the other arms are letter-score argmax (495/500 agreement measured earlier)',
                correct=dict(human_both=sum(human[u] == int(gold[u]) for u in human_ids),
                             full180_time_generated=sum(full[u] == int(gold[u]) for u in human_ids),
                             **{a: sum(pred[a][u] == int(gold[u]) for u in human_ids) for a in pred}),
                qcap_vs_human_both=fp.compare(pred['qcap'], human, human_ids, gold),
                qcap_frames_vs_human_both=fp.compare(pred['qcap_frames'], human, human_ids, gold))
        mean = lambda xs: sum(xs) / len(xs)
        value['captions'] = dict(
            mean_rows=mean([m['rows'] for m in meta.values()]),
            mean_caption_seconds=mean([m['caption_seconds'] for m in meta.values()]),
            mean_scoring_seconds=mean([m['scoring_seconds'] for m in meta.values()]),
            lines=sum(m['counts']['lines'] for m in meta.values()),
            parsed=sum(m['counts']['parsed'] for m in meta.values()),
            clamped=sum(m['counts']['clamped'] for m in meta.values()),
            unparsed=sum(m['counts']['unparsed'] for m in meta.values()),
            empty_windows=sum(m['counts']['empty_windows'] for m in meta.values()))
        value['mean_input_tokens'] = {a: mean([m['tokens'][a] for m in meta.values()]) for a in ARMS}
        value['criterion'] = read(roots[0] / 'experiment.json')['success_criterion']
    for r in roots:
        write(r / 'report.json', value)
    return dict(complete=complete, completed=len(scores), planned=len(planned))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    a.add_argument('--out', type=Path, required=True, nargs='+')
    a.add_argument('--shard', type=int, default=0)
    a.add_argument('--shards', type=int, default=1)
    a.add_argument('--gpu', choices=['0', '1', '2', '3'])
    x = a.parse_args()
    outs = [o.resolve() for o in x.out]
    if x.command == 'report':
        value = report(*outs)
    else:
        if len(outs) != 1:
            a.error('only report accepts several --out roots')
        out = outs[0]
        if x.command == 'prepare':
            value = prepare(out, x.shard, x.shards)
        elif x.command == 'verify':
            base.verify(out)
            value = dict(verified=True)
        elif x.command == 'supervise':
            if x.gpu is None:
                a.error('supervise needs an explicit --gpu')
            value = base.supervise(out, x.gpu, entry=ENTRY, summarize=lambda o: report(o), admission_mib=ADMISSION_MIB)
        else:
            value = work(out)
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
