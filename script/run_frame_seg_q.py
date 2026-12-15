"""Frame choice part 3c: question-best second per scene (method in script_core/frame_seg_q.py).

  prepare   CPU. Same segmentation as frame-seg (checked per question); similarity from frame-sim (hash kept).
  supervise --shard i --shards n --gpu 0123
  report    CPU. Gold labels are read only here. Adds cross-run comparisons with frame-seg when complete.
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
from script_core import frame_seg_q as fx
from script_core.frame_clean import paired, helps
from script_core.reader_calibration import argmax
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_seg_q.py'
FRAME_SIM = clean.WORK / 'frame-sim-500-20261126-r1'
FRAME_SEG = clean.WORK / 'frame-seg-500-20261126-r1'
rfs.fs = fx
CROSS = list(fx.MEDOID_TWIN.items()) + [('segK_qall', 'uniform_matchK')]


def prepare(out):
    import torch
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(FRAME_SIM / 'cohort.json')
    out.mkdir(parents=True)
    began = time.monotonic()
    ks, counts, spreads = [], {s: [] for s in fx.SELECTIONS}, {s: [] for s in fx.SELECTIONS}
    same = {s: [] for s in fx.MEDOID_TWIN}
    for uid in ids:
        src, case = FRAME_SIM / 'cases' / uid, out / 'cases' / uid
        shutil.copytree(src, case, ignore=shutil.ignore_patterns('frames_*.json', 'selection.json'))
        feat_file = rfs.FEATURES / f'{uid}.pt'
        feat = torch.load(feat_file, map_location='cpu', weights_only=True).float().numpy()
        sim_file = FRAME_SIM / 'cases' / uid / 'selection.json'
        similarity = read(sim_file)['similarity']
        chosen, info = fx.select(feat, similarity)
        prior_file = FRAME_SEG / 'cases' / uid / 'selection_seg.json'
        prior = read(prior_file)
        if prior['k'] != info['k'] or [list(b) for b in prior['bounds_k']] != [list(b) for b in info['bounds_k']] \
                or [list(b) for b in prior['bounds_16']] != [list(b) for b in info['bounds_16']]:
            raise ValueError('Segmentation differs from frame-seg for ' + uid)
        if chosen['uniform16'] != [f['time'] for f in read(case / 'frames.json')]:
            raise ValueError('Uniform 16 differs for ' + uid)
        for s, twin in fx.MEDOID_TWIN.items():
            same[s].append(len(set(chosen[s]) & set(prior['chosen'][twin])) / len(chosen[s]))
        ks.append(info['k'])
        for s in fx.SELECTIONS:
            write(case / f'frames_{s}.json', rfs.frame_list(uid, chosen[s]))
            counts[s].append(len(chosen[s])); spreads[s].append(fx.spread(chosen[s]))
        write(case / 'selection_seg_q.json', dict(chosen=chosen, **info,
              parent_files={str(p): sha(p) for p in (feat_file, prior_file, sim_file)}))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(FRAME_SIM / name, out / name)
    mean = lambda rows, key: round(sum(r[key] for r in rows) / len(rows), 1)
    summary = dict(mean_overlap_with_medoid_twin={s: round(sum(v) / len(v), 3) for s, v in same.items()},
                   k_le16=sum(k <= 16 for k in ks), k_lt16=sum(k < 16 for k in ks), k_min=min(ks), k_max=max(ks),
                   mean_frames={s: sum(v) / len(v) for s, v in counts.items()},
                   min_frames={s: min(v) for s, v in counts.items()}, max_frames={s: max(v) for s, v in counts.items()},
                   mean_spread={s: {key: mean(v, key) for key in v[0]} for s, v in spreads.items()},
                   prepare_seconds_cpu=round(time.monotonic() - began, 1))
    write(out / 'experiment.json', dict(
        version=fx.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(fx.ARMS),
        sources=dict(frame_sim=str(FRAME_SIM), frame_seg=str(FRAME_SEG), features=str(rfs.FEATURES)),
        segmentation='identical to frame-seg-scene-medoid-cover-v1 (checked per question: K, bounds at K and 16)',
        question_used='question text only (archived frame-sim similarity), no options; fill ignores the question',
        single_change='core frame of each segment: question-best second instead of medoid',
        primary=['segK_qcover vs uniform16', 'segK_qcover vs segK_cover (frame-seg)'],
        frames='shown in time order, height 252, same frame note (says "sampled uniformly"; n = count)',
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in fx.comparisons()],
        cross_run=[dict(a=a, b=b, b_from=str(FRAME_SEG)) for a, b in CROSS],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'cross-run comparisons use the frame-seg run scores (same reader and inputs; uniform16 '
                  'agreement between the runs is reported)'],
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
    out = {}
    for f in root.glob('shards/s*/runs/*/scores.json'):
        r = read(f)
        out[r['question_id']] = r
    return out


def report(out):
    value = rfs.report(out)
    if not value.get('complete'):
        return value
    ids = read(out / 'cohort.json')
    cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
    k = {u: read(out / 'cases' / u / 'selection_seg_q.json')['k'] for u in ids}
    subsets = dict(k_le16=[u for u in ids if k[u] <= 16], k_gt16=[u for u in ids if k[u] > 16])
    mine = scores_of(out)
    scores = {u: {a: mine[u][a]['normalized'] for a in fx.ARMS} for u in ids}
    value.update(fx.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], subsets))
    value['subset_sizes'] = {n: len(v) for n, v in subsets.items()}
    seg = scores_of(FRAME_SEG)
    if len(seg) == len(ids):
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'], **subsets)
        pred = lambda src, arm: {u: argmax(src[u][arm]['normalized']) for u in ids}
        value['uniform16_agreement_with_frame_seg'] = {
            t: sum(argmax(mine[u][f'{t}+uniform16']['normalized']) == argmax(seg[u][f'{t}+uniform16']['normalized'])
                   for u in ids) for t in fx.TEXTS}
        cross = []
        for t in fx.TEXTS:
            for a, b in CROSS:
                pa, pb = pred(mine, f'{t}+{a}'), pred(seg, f'{t}+{b}')
                r = {g: paired(pa, pb, us, gold) for g, us in groups.items()}
                cross.append(dict(a=f'{t}+{a}', b=f'{t}+{b} (frame-seg)', helps_on_rest=helps(r['rest']), **r))
        value['cross_run_comparisons'] = cross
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
