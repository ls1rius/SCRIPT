"""Frame choice: VideoTree-selected seconds + question-frame similarity (method in script_core/frame_sim.py).

  prepare   CPU. EVA-CLIP-8B text features of the question text (no options), cosine with the archived
            1 fps image features, frame choice per selection, inputs copied from frame-clean, freeze.
  supervise --shard i --shards n --gpu 0123   (shared-GPU admission, no automatic retry)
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
from script_core import frame_sim as fs
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_sim.py'
WORK = clean.WORK
FRAME_CLEAN = WORK / 'frame-clean-500-20261126-r1'
VIDEOTREE = WORK / 'VideoTree-metrics-500-20261111-r2'
FEATURES = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema_features')
EVA = Path('/mnt/ssd2/hli/work/checkpoints/BAAI/EVA-CLIP-8B')
TEXT_FILES = dict(qonly='question_only', full='full180_time')


def question_features(texts):
    """Same chunked EVA-CLIP text encoding as backend.clip_text, on CPU in float32."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(EVA, local_files_only=True)
    model = AutoModel.from_pretrained(EVA, torch_dtype=torch.float32, trust_remote_code=True,
                                      low_cpu_mem_usage=True, local_files_only=True).eval()
    maximum = model.config.text_config.max_position_embeddings
    out, chunks = [], []
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
        parts = [ids[i:i + maximum - 2] for i in range(0, len(ids), maximum - 2)] or [[]]
        rows = [tokenizer.prepare_for_model(p, add_special_tokens=True, return_attention_mask=True,
                                            truncation=False) for p in parts]
        enc = tokenizer.pad(rows, padding='max_length', max_length=maximum, return_tensors='pt')
        with torch.inference_mode():
            v = model.encode_text(enc.input_ids, attention_mask=enc.attention_mask).float()
            v = torch.nn.functional.normalize(v, dim=-1).mean(dim=0)
            out.append(torch.nn.functional.normalize(v, dim=-1))
        chunks.append(len(parts))
    return torch.stack(out), chunks


def frame_list(uid, times):
    return [dict(time=t, path=str(probe.FRAMES / uid / f'{t}.jpg'), sha256=sha(probe.FRAMES / uid / f'{t}.jpg'))
            for t in times]


def prepare(out):
    import torch
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(FRAME_CLEAN / 'report.json').get('complete'):
        raise ValueError('frame-clean is not complete')
    clean.verify(FRAME_CLEAN)
    ids = read(FRAME_CLEAN / 'cohort.json')
    questions = {u: read(FRAME_CLEAN / 'cases' / u / 'question.json') for u in ids}
    began = time.monotonic()
    text, chunks = question_features([questions[u]['question'] for u in ids])
    encode_seconds = time.monotonic() - began
    out.mkdir(parents=True)
    fallback = dict(no_videotree=0, videotree_short=0)
    spreads = {s: [] for s in fs.SELECTIONS}
    overlap = []
    for i, uid in enumerate(ids):
        src, case = FRAME_CLEAN / 'cases' / uid, out / 'cases' / uid
        shutil.copytree(src, case)          # question, uniform frames.json, all arms (gates read these)
        feat_file = FEATURES / f'{uid}.pt'
        feat = torch.load(feat_file, map_location='cpu', weights_only=True).float()
        if feat.shape[0] != fs.SECONDS:
            raise ValueError('Feature rows != 180 for ' + uid)
        sim = (torch.nn.functional.normalize(feat, dim=-1) @ text[i]).tolist()
        depth = VIDEOTREE / 'runs' / uid / 'depth.json'
        vt = read(depth)['selected_seconds'] if depth.exists() else None
        chosen, flags = fs.select(sim, vt)
        if chosen['uniform16'] != [f['time'] for f in read(case / 'frames.json')]:
            raise ValueError('Uniform 16 differs from frame-clean for ' + uid)
        for k in fallback:
            fallback[k] += bool(flags[k])
        for s in fs.SELECTIONS:
            write(case / f'frames_{s}.json', frame_list(uid, chosen[s]))
            spreads[s].append(fs.spread(chosen[s]))
        overlap.append(len(set(chosen['vt_sim16']) & set(chosen['sim16'])))
        used = [src / 'question.json', feat_file] + ([depth] if depth.exists() else [])
        write(case / 'selection.json', dict(similarity=sim, videotree_seconds=vt, flags=flags, chosen=chosen,
              text_chunks=chunks[i], parent_files={str(p): sha(p) for p in used}))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(FRAME_CLEAN / name, out / name)
    mean = lambda rows, k: sum(r[k] for r in rows) / len(rows)
    write(out / 'experiment.json', dict(
        version=fs.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(fs.ARMS),
        sources=dict(frame_clean=str(FRAME_CLEAN), videotree=str(VIDEOTREE), features=str(FEATURES), eva=str(EVA)),
        similarity='cosine(EVA-CLIP-8B projected image feature of each 1 fps frame, EVA-CLIP-8B text feature of '
                   'the question text only, no options); text chunked by 75 tokens and averaged as backend.clip_text',
        frames='16 per arm, shown in time order, height 252, same frame note as frame-probe-A-v1 '
               '(the note says "sampled uniformly" also for chosen frames; kept identical on purpose)',
        uniform16='rescored in this run; argmax agreement with frame-clean reported',
        fallbacks=fallback, mean_spread={s: {k: mean(v, k) for k in v[0]} for s, v in spreads.items()},
        mean_overlap_vt_sim16_sim16=sum(overlap) / len(overlap), text_encode_seconds_cpu=encode_seconds,
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in fs.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300, all 500 also reported)',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'VideoTree selections come from the archived Qwen2.5-VL-7B VideoTree run (caption-based relevance)'],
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
    return dict(questions=len(ids), fallbacks=fallback, encode_seconds=round(encode_seconds, 1),
                mean_overlap_vt_sim16_sim16=sum(overlap) / len(overlap),
                mean_spread={s: {k: round(mean(v, k), 1) for k in v[0]} for s, v in spreads.items()})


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
    mine = ids[shard::shards]
    for index, uid in enumerate(mine):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
              planned=len(mine), stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
        case = out / 'cases' / uid
        finals = {t: read(case / 'arms' / (f + '.json'))['final_input'] for t, f in TEXT_FILES.items()}
        value = dict(question_id=uid)
        sync()
        t0 = time.monotonic()
        for s in fs.SELECTIONS:
            frames = read(case / f'frames_{s}.json')
            images = frame_scorer.images(frames)
            for t in fs.TEXTS:
                value[f'{t}+{s}'] = frame_scorer.letters(finals[t], frames, images)
        sync()
        value.update(seconds=time.monotonic() - t0, complete=True, at=now(),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(shard=shard, completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(mine), planned=len(mine),
                                         pid=os.getpid()))


def supervise(out, shard, shards, gpus):
    # same supervisor as frame-clean, pointed at this entry
    clean.ENTRY = ENTRY
    return clean.supervise(out, shard, shards, gpus)


def report(out):
    results = {}
    for f in out.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        if r['question_id'] in results:
            raise ValueError('Question done twice')
        results[r['question_id']] = r
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=fs.VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        scores = {u: {a: results[u][a]['normalized'] for a in fs.ARMS} for u in ids}
        value.update(fs.evaluate(scores, gold, cohorts['dev'], cohorts['rest']))
    if results:
        agree = {'questions': 0, 'qonly+uniform16': 0, 'full+uniform16': 0}
        for u, r in results.items():
            prior = read(next(iter(FRAME_CLEAN.glob(f'shards/s*/runs/{u}/scores.json'))))
            agree['questions'] += 1
            for arm, key in (('qonly+uniform16', 'qonly+F'), ('full+uniform16', 'full+F')):
                agree[arm] += fs.argmax(r[arm]['normalized']) == fs.argmax(prior[key]['normalized'])
        value['uniform16_agreement_with_frame_clean'] = agree
        rs = list(results.values())
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in fs.ARMS}
        value['mean_seconds'] = sum(r['seconds'] for r in rs) / len(rs)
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
        supervise(out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
