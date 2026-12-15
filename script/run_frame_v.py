"""Scheme V: unlimited-count scene frames and three improvements (method in script_core/frame_v.py).

  prepare   CPU. Same segmentation as frame-seg (checked per question); question similarity from frame-sim
            (re-encoded once and compared); EVA-CLIP-8B text features of question + options on CPU; freeze.
  supervise --shard i --shards n --gpu 0123   (shared-GPU admission, waits for memory, no automatic retry)
  report    CPU. Gold labels are read only here.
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
from script_core import frame_v as fv
from script_core.frame_clean import paired, helps
from script_core.reader_calibration import argmax
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_v.py'
FRAME_SIM = clean.WORK / 'frame-sim-500-20261126-r1'
FRAME_SEG = clean.WORK / 'frame-seg-500-20261126-r1'
FRAME_SEG_Q = clean.WORK / 'frame-seg-qbest-500-20261127-r1'
CATEGORIES = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema/categories.json')
rfs.fs = fv


def option_texts(q):
    question, options = q['question'], q['options']
    if len(options) != 5:
        raise ValueError('expected five options')
    return [f'{question} Options: ' + '; '.join(options)], [f'{question} {o}' for o in options]


def prepare(out):
    import numpy as np
    import torch
    if out.exists():
        raise ValueError('Use a new directory')
    for root in (FRAME_SIM, FRAME_SEG, FRAME_SEG_Q):
        if not read(root / 'report.json').get('complete'):
            raise ValueError(f'{root} is not complete')
    ids = read(FRAME_SIM / 'cohort.json')
    questions = {u: read(FRAME_SIM / 'cases' / u / 'question.json') for u in ids}
    began = time.monotonic()
    texts, owner = [], []
    for u in ids:
        cat, per = option_texts(questions[u])
        for kind, rows in (('q', [questions[u]['question']]), ('qo_cat', cat), ('qo_max', per)):
            texts += rows
            owner += [(u, kind)] * len(rows)
    feats, chunks = rfs.question_features(texts)
    encode_seconds = time.monotonic() - began
    by = {}
    for (u, kind), f, c in zip(owner, feats.numpy().astype(np.float64), chunks):
        by.setdefault(u, {}).setdefault(kind, []).append((f, c))
    out.mkdir(parents=True)
    ks, caps, counts, spreads, reenc = [], [], {s: [] for s in fv.SELECTIONS}, {s: [] for s in fv.SELECTIONS}, []
    overlap = {s: [] for s in ('v_qo_cat', 'v_qo_max', 'v_rel8')}
    for uid in ids:
        src, case = FRAME_SIM / 'cases' / uid, out / 'cases' / uid
        shutil.copytree(src, case, ignore=shutil.ignore_patterns('frames_*.json', 'selection.json'))
        feat_file = rfs.FEATURES / f'{uid}.pt'
        feat = torch.load(feat_file, map_location='cpu', weights_only=True).float().numpy()
        x = fv.fg.normalize(feat)
        sim_file = src / 'selection.json'
        similarity = read(sim_file)['similarity']
        q_again = fv.option_similarity(x, [by[uid]['q'][0][0]], 'qo_cat')
        reenc.append(float(np.max(np.abs(q_again - np.asarray(similarity)))))
        qo_cat = fv.option_similarity(x, [f for f, _ in by[uid]['qo_cat']], 'qo_cat')
        qo_max = fv.option_similarity(x, [f for f, _ in by[uid]['qo_max']], 'qo_max')
        chosen, info = fv.select(feat, similarity, qo_cat, qo_max)
        prior_file = FRAME_SEG / 'cases' / uid / 'selection_seg.json'
        prior = read(prior_file)
        if prior['k'] != info['k'] or [list(b) for b in prior['bounds_k']] != [list(b) for b in info['bounds_k']] \
                or [list(b) for b in prior['bounds_16']] != [list(b) for b in info['bounds_16']]:
            raise ValueError('Segmentation differs from frame-seg for ' + uid)
        qbest_file = FRAME_SEG_Q / 'cases' / uid / 'selection_seg_q.json'
        if chosen['v'] != read(qbest_file)['chosen']['segK_qall']:
            raise ValueError('Base V differs from frame-seg-qbest segK_qall for ' + uid)
        if chosen['uniform16'] != [f['time'] for f in read(case / 'frames.json')]:
            raise ValueError('Uniform 16 differs for ' + uid)
        for s in overlap:
            overlap[s].append(len(set(chosen[s]) & set(chosen['v'])) / len(chosen['v']))
        ks.append(info['k']); caps.append(info['rel8_scene_cap_used'])
        for s in fv.SELECTIONS:
            write(case / f'frames_{s}.json', rfs.frame_list(uid, chosen[s]))
            counts[s].append(len(chosen[s])); spreads[s].append(fv.spread(chosen[s]))
        write(case / 'selection_v.json', dict(
            chosen=chosen, **info, similarity_q=similarity, similarity_qo_cat=qo_cat.tolist(),
            similarity_qo_max=qo_max.tolist(),
            texts=dict(qo_cat=option_texts(questions[uid])[0], qo_max=option_texts(questions[uid])[1]),
            text_chunks={k: [c for _, c in v] for k, v in by[uid].items()},
            parent_files={str(p): sha(p) for p in (feat_file, prior_file, qbest_file, sim_file)}))
    if max(reenc) > 1e-4:
        raise ValueError(f'Re-encoded question similarity differs from frame-sim by {max(reenc)}')
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(FRAME_SIM / name, out / name)
    mean = lambda rows, key: round(sum(r[key] for r in rows) / len(rows), 1)
    summary = dict(
        k_le16=sum(k <= 16 for k in ks), k_gt8=sum(k > 8 for k in ks), k_gt4=sum(k > 4 for k in ks),
        k_min=min(ks), k_max=max(ks), question_reencode_max_abs_diff=max(reenc),
        rel8_cap_raised_questions=sum(c > fv.SCENE_CAP for c in caps),
        mean_overlap_with_v={s: round(sum(v) / len(v), 3) for s, v in overlap.items()},
        mean_frames={s: round(sum(v) / len(v), 2) for s, v in counts.items()},
        min_frames={s: min(v) for s, v in counts.items()}, max_frames={s: max(v) for s, v in counts.items()},
        mean_spread={s: {key: mean(v, key) for key in v[0]} for s, v in spreads.items()},
        text_encode_seconds_cpu=round(encode_seconds, 1), prepare_seconds_cpu=round(time.monotonic() - began, 1))
    write(out / 'experiment.json', dict(
        version=fv.VERSION, scheme='V', created_at=now(), entry=ENTRY, planned=len(ids), arms=list(fv.ARMS),
        sources=dict(frame_sim=str(FRAME_SIM), frame_seg=str(FRAME_SEG), frame_seg_qbest=str(FRAME_SEG_Q),
                     features=str(rfs.FEATURES), eva=str(rfs.EVA)),
        base='V = frame-seg-qbest segK_qall (checked per question)',
        directions={'1_fewer_frames': 'N = 4, 8: uniform vs fixed-N segments (medoid / question-best) vs V ranked scenes',
                    '2_extra_frames': 'V + 8 by question similarity (cap 3 per scene, >= 2 s apart) vs V + 8 '
                                      'farthest point vs uniform with the same count',
                    '3_relevance_signal': 'V with question+options similarity (one concatenated text, or max over '
                                          '"question + option i")'},
        options_used='only in the relevance signal of v_qo_cat / v_qo_max (and for scoring, as always); never gold',
        frames='shown in time order, height 252, same frame note as frame-seg (says "sampled uniformly")',
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in fv.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300, all 500 also reported)',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'many comparisons in one run; no multiple-comparison correction'],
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
    k = {u: read(out / 'cases' / u / 'selection_v.json')['k'] for u in ids}
    cats = {row[1]: row[3] for row in read(CATEGORIES)}
    subsets = dict(k_le16=[u for u in ids if k[u] <= 16], k_gt16=[u for u in ids if k[u] > 16],
                   not_summary_category=[u for u in ids if 1 not in cats[u]])
    mine = scores_of(out)
    scores = {u: {a: mine[u][a]['normalized'] for a in fv.ARMS} for u in ids}
    value.update(fv.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], subsets))
    value['subset_sizes'] = {n: len(v) for n, v in subsets.items()}
    prior = scores_of(FRAME_SEG_Q)
    if len(prior) == len(ids):
        value['v_agreement_with_frame_seg_qbest_segK_qall'] = {
            t: sum(argmax(mine[u][f'{t}+v']['normalized']) == argmax(prior[u][f'{t}+segK_qall']['normalized'])
                   for u in ids) for t in fv.TEXTS}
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
