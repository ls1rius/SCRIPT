"""Frame choice part 3c: scenes cut on LaViLa captions (method in script_core/frame_seg_text.py).

  encode    CPU. EVA-CLIP-8B text features of every per-second LaViLa caption (leading #tag removed),
            written to TEXT_FEATURES/<uid>.npy (180 x 1280, L2-normalized). Same encoding as backend.clip_text;
            batches are padded to their longest caption (checked identical to max_length padding).
  stats     CPU. K distribution of the caption segmentation for a given gain (no scores read).
  prepare   CPU. Caption segmentation, image medoids / fill; inputs copied from frame-sim; freeze.
  supervise --shard i --shards n --gpu 0123
  report    CPU. Gold labels are read only here. Adds cross-run comparisons with the image-feature runs.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_frame_clean as clean
from script import run_frame_sim as rfs
from script_core import frame_seg_text as ft
from script_core.frame_clean import paired, helps
from script_core.reader_calibration import argmax
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_seg_text.py'
FRAME_SIM = clean.WORK / 'frame-sim-500-20261126-r1'
FRAME_SEG = clean.WORK / 'frame-seg-500-20261126-r1'
FRAME_NOFILL = clean.WORK / 'frame-seg-nofill-500-20261126-r1'
LAVILA = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema/lavila_subset.json')
TEXT_FEATURES = clean.WORK / 'lavila-text-features-eva8b-20261126'
rfs.fs = ft
# text arm -> (image-feature run, arm there)
CROSS = dict(seg16_medoid=FRAME_SEG, segK_cover=FRAME_SEG, segK_all=FRAME_SEG,
             segK_short=FRAME_NOFILL, segK_only=FRAME_NOFILL)


def strip(caption):
    return re.sub(r'^\s*#\w+\s+', '', caption).strip()


def encode(batch=128):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    if TEXT_FEATURES.exists():
        raise ValueError('Text features already exist: ' + str(TEXT_FEATURES))
    captions = read(LAVILA)
    ids = read(FRAME_SIM / 'cohort.json')
    texts = sorted({strip(c) for u in ids for c in captions[u]})
    tokenizer = AutoTokenizer.from_pretrained(rfs.EVA, local_files_only=True)
    model = AutoModel.from_pretrained(rfs.EVA, torch_dtype=torch.float32, trust_remote_code=True,
                                      low_cpu_mem_usage=True, local_files_only=True).eval()
    maximum = model.config.text_config.max_position_embeddings
    rows = {t: tokenizer.prepare_for_model(tokenizer.encode(t, add_special_tokens=False, truncation=False),
                                           add_special_tokens=True, return_attention_mask=True, truncation=False)
            for t in texts}
    long = [t for t, r in rows.items() if len(r['input_ids']) > maximum]
    if long:
        raise ValueError(f'{len(long)} captions longer than one chunk')
    order = sorted(texts, key=lambda t: len(rows[t]['input_ids']))
    began, vec = time.monotonic(), {}
    check = None
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        enc = tokenizer.pad([rows[t] for t in part], padding='longest', return_tensors='pt')
        with torch.inference_mode():
            v = torch.nn.functional.normalize(model.encode_text(enc.input_ids, attention_mask=enc.attention_mask)
                                              .float(), dim=-1)
            if check is None:              # same as backend.clip_text padding to max_length
                full = tokenizer.pad([rows[part[-1]]], padding='max_length', max_length=maximum, return_tensors='pt')
                ref = torch.nn.functional.normalize(model.encode_text(full.input_ids,
                                                    attention_mask=full.attention_mask).float(), dim=-1)
                check = float((ref[0] - v[-1]).abs().max())
                if check > 1e-4:
                    raise ValueError(f'longest padding differs from max_length padding: {check}')
        for t, row in zip(part, v.numpy()):
            vec[t] = row
        if i // batch % 50 == 0:
            print(f'{i + len(part)}/{len(order)} {time.monotonic() - began:.0f}s', flush=True)
    TEXT_FEATURES.mkdir(parents=True)
    for u in ids:
        np.save(TEXT_FEATURES / f'{u}.npy', np.stack([vec[strip(c)] for c in captions[u]]).astype(np.float32))
    write(TEXT_FEATURES / 'manifest.json', dict(
        created_at=now(), source=str(LAVILA), source_sha256=sha(LAVILA), model=str(rfs.EVA),
        captions=sum(len(captions[u]) for u in ids), unique=len(texts), tag_removed=r'^\s*#\w+\s+',
        padding='longest in batch', padding_check_max_abs_diff=check, seconds_cpu=round(time.monotonic() - began, 1),
        files={f'{u}.npy': sha(TEXT_FEATURES / f'{u}.npy') for u in ids}))
    return dict(unique=len(texts), seconds=round(time.monotonic() - began, 1), padding_check=check)


def load(uid):
    import numpy as np
    import torch
    image = torch.load(rfs.FEATURES / f'{uid}.pt', map_location='cpu', weights_only=True).float().numpy()
    return image, np.load(TEXT_FEATURES / f'{uid}.npy')


def stats(gain):
    import numpy as np
    ks = []
    for uid in read(FRAME_SIM / 'cohort.json'):
        image, text = load(uid)
        ks.append(ft.select(image, text, gain)[1]['k'])
    k = np.array(ks)
    return dict(gain=gain, median=float(np.median(k)), p10=float(np.percentile(k, 10)),
                p90=float(np.percentile(k, 90)), min=int(k.min()), max=int(k.max()),
                le16=int((k <= 16).sum()), lt16=int((k < 16).sum()))


def prepare(out):
    import numpy as np
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(FRAME_SIM / 'cohort.json')
    out.mkdir(parents=True)
    began = time.monotonic()
    ks, shorts = [], []
    counts, spreads, gaps = ({s: [] for s in ft.SELECTIONS} for _ in range(3))
    same_as_image = {s: 0 for s in ft.SEG}
    for uid in ids:
        src, case = FRAME_SIM / 'cases' / uid, out / 'cases' / uid
        shutil.copytree(src, case, ignore=shutil.ignore_patterns('frames_*.json', 'selection.json'))
        image, text = load(uid)
        chosen, info = ft.select(image, text)
        if chosen['uniform16'] != [f['time'] for f in read(case / 'frames.json')]:
            raise ValueError('Uniform 16 differs for ' + uid)
        img = dict(read(FRAME_SEG / 'cases' / uid / 'selection_seg.json')['chosen'],
                   **read(FRAME_NOFILL / 'cases' / uid / 'selection_seg_extra.json')['chosen'])
        for s in ft.SEG:
            same_as_image[s] += chosen[s] == img[s]
        ks.append(info['k']); shorts.append(info['short_segments_16'])
        for s in ft.SELECTIONS:
            write(case / f'frames_{s}.json', rfs.frame_list(uid, chosen[s]))
            t = chosen[s]
            counts[s].append(len(t)); spreads[s].append(ft.spread(t))
            gaps[s].append(max((b - a for a, b in zip(t, t[1:])), default=ft.SECONDS))
        write(case / 'selection_seg_text.json', dict(chosen=chosen, **info, parent_files={
            str(p): sha(p) for p in (rfs.FEATURES / f'{uid}.pt', TEXT_FEATURES / f'{uid}.npy')}))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(FRAME_SIM / name, out / name)
    k = np.array(ks)
    mean = lambda rows, key: round(sum(r[key] for r in rows) / len(rows), 1)
    summary = dict(
        k=dict(median=float(np.median(k)), p10=float(np.percentile(k, 10)), p90=float(np.percentile(k, 90)),
               min=int(k.min()), max=int(k.max()), le16=int((k <= 16).sum()), lt16=int((k < 16).sum())),
        mean_frames={s: sum(v) / len(v) for s, v in counts.items()},
        mean_max_gap={s: round(sum(v) / len(v), 1) for s, v in gaps.items()},
        short_segments_le5s_of_16=round(float(np.mean(shorts)), 2),
        mean_spread={s: {key: mean(v, key) for key in v[0]} for s, v in spreads.items()},
        identical_to_image_run=same_as_image, prepare_seconds_cpu=round(time.monotonic() - began, 1))
    write(out / 'experiment.json', dict(
        version=ft.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(ft.ARMS),
        sources=dict(frame_sim=str(FRAME_SIM), image_features=str(rfs.FEATURES), lavila=str(LAVILA),
                     text_features=str(TEXT_FEATURES), text_manifest_sha256=sha(TEXT_FEATURES / 'manifest.json'),
                     image_runs=[str(FRAME_SEG), str(FRAME_NOFILL)]),
        segmentation=dict(features='EVA-CLIP-8B text feature of each per-second LaViLa caption (#tag removed)',
                          method='same DP as frame-seg (frame_seg.segment_all), min_len %d' % ft.fg.MIN_LEN,
                          k_rule='same rule as frame-seg (frame_seg.choose_k), gain %s; fixed from caption '
                                 'feature K statistics only, before any scoring' % ft.GAIN),
        core_frame='unchanged: image-feature medoid inside each caption segment',
        fill='unchanged: greedy farthest point on image features and time',
        question_used=False,
        frames='shown in time order, height 252, same frame note (says "sampled uniformly"; n = count)',
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in ft.comparisons()],
        cross_run=[dict(a=s, b=s, b_from=str(r)) for s, r in CROSS.items()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'LaViLa captions are also the reader text for full+; segmentation does not see the question'],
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


def scores_of(root):
    return {read(f)['question_id']: read(f) for f in root.glob('shards/s*/runs/*/scores.json')}


def report(out):
    value = rfs.report(out)
    if not value.get('complete'):
        return value
    ids = read(out / 'cohort.json')
    cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
    k = {u: read(out / 'cases' / u / 'selection_seg_text.json')['k'] for u in ids}
    subsets = dict(k_le16=[u for u in ids if k[u] <= 16], k_gt16=[u for u in ids if k[u] > 16])
    mine = scores_of(out)
    scores = {u: {a: mine[u][a]['normalized'] for a in ft.ARMS} for u in ids}
    value.update(ft.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], subsets))
    value['subset_sizes'] = {n: len(v) for n, v in subsets.items()}
    groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'], **subsets)
    pred = lambda src, arm: {u: argmax(src[u][arm]['normalized']) for u in ids}
    other = {r: scores_of(r) for r in set(CROSS.values())}
    if all(len(v) == len(ids) for v in other.values()):
        value['uniform16_agreement'] = {str(r): {t: sum(pred(mine, f'{t}+uniform16')[u] == pred(v, f'{t}+uniform16')[u]
                                                      for u in ids) for t in ft.TEXTS} for r, v in other.items()}
        cross = []
        for t in ft.TEXTS:
            for s, r in CROSS.items():
                pa, pb = pred(mine, f'{t}+{s}'), pred(other[r], f'{t}+{s}')
                res = {g: paired(pa, pb, us, gold) for g, us in groups.items()}
                cross.append(dict(a=f'{t}+{s} (caption cut)', b=f'{t}+{s} (image cut)', helps_on_rest=helps(res['rest']),
                                  **res))
        value['cross_run_comparisons'] = cross
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('encode')
    sub.add_parser('stats').add_argument('--gain', type=float, default=ft.GAIN)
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
    if a.cmd == 'encode':
        print(json.dumps(encode(), indent=1))
    elif a.cmd == 'stats':
        print(json.dumps(stats(a.gain), indent=1))
    elif a.cmd == 'prepare':
        print(json.dumps(prepare(a.out.resolve()), indent=1))
    elif a.cmd == 'work':
        rfs.work(a.out.resolve(), a.shard, a.shards)
    elif a.cmd == 'supervise':
        clean.ENTRY = ENTRY
        clean.supervise(a.out.resolve(), a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(a.out.resolve()), indent=1))


if __name__ == '__main__':
    main()
