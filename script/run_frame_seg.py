"""Frame choice part 3: scene segmentation + medoid frames (method in script_core/frame_seg.py).

  prepare   CPU. Archived EVA-CLIP-8B image features -> segmentation, medoids, fill; SCRIPT/N scenes from the
            Q4 adaptive 500 archive; inputs copied from frame-sim; freeze.
  supervise --shard i --shards n --gpu 0123
  report    CPU. Gold labels are read only here. Also reported on K <= 16 and K > 16 questions.
Worker is the frame-sim one, run with this module's selections.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_frame_clean as clean
from script import run_frame_sim as rfs
from script_core import frame_seg as fg
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_seg.py'
FRAME_SIM = clean.WORK / 'frame-sim-500-20261126-r1'
Q4 = clean.WORK / 'Q4-adaptive-500-20261105-r1'
rfs.fs = fg                       # worker / report iterate this module's SELECTIONS, TEXTS, ARMS


def prepare(out):
    import numpy as np
    import torch
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(FRAME_SIM / 'report.json').get('complete'):
        raise ValueError('frame-sim is not complete')
    clean.verify(FRAME_SIM)
    ids = read(FRAME_SIM / 'cohort.json')
    out.mkdir(parents=True)
    began = time.monotonic()
    ks, counts, hits, spreads = [], {s: [] for s in fg.SELECTIONS}, [], {s: [] for s in fg.SELECTIONS}
    same = dict(segK_cover_eq_seg16=0, script_eq_segK_cover=0)
    for uid in ids:
        src, case = FRAME_SIM / 'cases' / uid, out / 'cases' / uid
        shutil.copytree(src, case, ignore=shutil.ignore_patterns('frames_*.json', 'selection.json'))
        feat_file = rfs.FEATURES / f'{uid}.pt'
        feat = torch.load(feat_file, map_location='cpu', weights_only=True).float().numpy()
        archive = Q4 / 'cases' / uid / 'archive.json'
        scenes = [s['interval'] for s in read(archive)['scenes']]
        chosen, info = fg.select(feat, scenes)
        if chosen['uniform16'] != [f['time'] for f in read(case / 'frames.json')]:
            raise ValueError('Uniform 16 differs for ' + uid)
        ks.append(info['k']); hits.append(info['uniform16_scenes_hit'])
        same['segK_cover_eq_seg16'] += chosen['segK_cover'] == chosen['seg16_medoid']
        same['script_eq_segK_cover'] += chosen['script_scene_cover'] == chosen['segK_cover']
        for s in fg.SELECTIONS:
            write(case / f'frames_{s}.json', rfs.frame_list(uid, chosen[s]))
            counts[s].append(len(chosen[s])); spreads[s].append(fg.spread(chosen[s]))
        write(case / 'selection_seg.json', dict(chosen=chosen, **info,
              parent_files={str(p): sha(p) for p in (feat_file, archive)}))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(FRAME_SIM / name, out / name)
    k = np.array(ks)
    mean = lambda rows, key: round(sum(r[key] for r in rows) / len(rows), 1)
    summary = dict(
        k=dict(median=float(np.median(k)), p10=float(np.percentile(k, 10)), p90=float(np.percentile(k, 90)),
               max=int(k.max()), le16=int((k <= 16).sum()), gt16=int((k > 16).sum())),
        uniform16_hits_all_k_scenes=int(sum(h == kk for h, kk in zip(hits, ks))),
        mean_frames={s: sum(v) / len(v) for s, v in counts.items()}, max_frames={s: max(v) for s, v in counts.items()},
        mean_spread={s: {key: mean(v, key) for key in v[0]} for s, v in spreads.items()}, identical=same,
        prepare_seconds_cpu=round(time.monotonic() - began, 1))
    write(out / 'experiment.json', dict(
        version=fg.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(fg.ARMS),
        sources=dict(frame_sim=str(FRAME_SIM), q4_scenes=str(Q4), features=str(rfs.FEATURES)),
        segmentation=dict(features='archived EVA-CLIP-8B 1 fps image features, L2-normalized',
                          method='optimal contiguous K-segmentation (DP, within-segment squared error)',
                          min_len=fg.MIN_LEN, max_k=fg.MAX_K, gain=fg.GAIN,
                          k_rule='smallest K whose next split gains < gain * cost(1); set from feature statistics of '
                                 'the 500 videos only (median K 17, both K <= 16 and K > 16 frequent), '
                                 'before any scoring'),
        core_frame='medoid (max mean cosine within segment), boundary seconds excluded for segments >= 5 s',
        fill='greedy farthest point, d = |dt| / 11.25 + (1 - cos) / median pairwise (1 - cos)',
        question_used=False,
        frames='shown in time order, height 252, same frame note as before (says "sampled uniformly"; n = count)',
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in fg.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300, all 500, K<=16 and '
                  'K>16 subsets also reported)',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'segK_cover equals seg16_medoid on K > 16 questions; segK_all equals segK_cover on K <= 16'],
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


def report(out):
    value = rfs.report(out)
    if value.get('complete'):
        ids = read(out / 'cohort.json')
        k = {u: read(out / 'cases' / u / 'selection_seg.json')['k'] for u in ids}
        subsets = dict(k_le16=[u for u in ids if k[u] <= 16], k_gt16=[u for u in ids if k[u] > 16])
        results = {read(f)['question_id']: read(f) for f in out.glob('shards/s*/runs/*/scores.json')}
        scores = {u: {a: results[u][a]['normalized'] for a in fg.ARMS} for u in ids}
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        value.update(fg.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], subsets))
        value['subset_sizes'] = {n: len(v) for n, v in subsets.items()}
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
        rfs.work(out, a.shard, a.shards)
    elif a.cmd == 'supervise':
        clean.ENTRY = ENTRY
        clean.supervise(out, a.shard, a.shards, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
