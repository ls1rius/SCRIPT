"""Frame choice part 2 (method in script_core/frame_sim_plus.py).

  prepare   CPU. Reuse frame-sim similarities / VideoTree seconds, add SCRIPT kept / direct seconds from the
            Q4 reader replay, choose frames, copy inputs, freeze.
  supervise --shard i --shards n --gpu 0123
  report    CPU. Gold labels are read only here.
Worker and report are the frame-sim ones, run with this module's selections.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_frame_clean as clean
from script import run_frame_sim as rfs
from script_core import frame_sim_plus as fsp
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_frame_sim_plus.py'
FRAME_SIM = clean.WORK / 'frame-sim-500-20261126-r1'
REPLAY = clean.WORK / 'Q4-reader-replay-500-20261112-r1'
rfs.fs = fsp                      # worker / report iterate this module's SELECTIONS, TEXTS, ARMS


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(FRAME_SIM / 'report.json').get('complete'):
        raise ValueError('frame-sim is not complete')
    clean.verify(FRAME_SIM)
    ids = read(FRAME_SIM / 'cohort.json')
    out.mkdir(parents=True)
    counts = dict(no_direct=0, no_videotree=0, **{f'short_{s}': 0 for s in
                  ('script_sim16', 'script_direct_sim16', 'u16_sim8', 'u16_vt_sim8', 'u16_script_sim8')})
    pools, spreads = dict(kept=[], direct=[]), {s: [] for s in fsp.SELECTIONS}
    for uid in ids:
        src, case = FRAME_SIM / 'cases' / uid, out / 'cases' / uid
        shutil.copytree(src, case, ignore=shutil.ignore_patterns('frames_*.json'))
        prior = read(src / 'selection.json')
        kept_file = REPLAY / 'cases' / uid / 'arms' / 'kept_time.json'
        direct_file = REPLAY / 'cases' / uid / 'arms' / 'direct_only.json'
        kept_arm = read(kept_file)
        if kept_arm['final_input'] != read(case / 'arms' / 'kept_time.json')['final_input']:
            raise ValueError('Replay kept_time differs from the frame-clean kept input for ' + uid)
        kept, direct = fsp.pool_seconds(kept_arm['rows']), fsp.pool_seconds(read(direct_file)['rows'])
        chosen, flags = fsp.select(prior['similarity'], prior['videotree_seconds'], kept, direct)
        if chosen['uniform16'] != [f['time'] for f in read(case / 'frames.json')]:
            raise ValueError('Uniform 16 differs for ' + uid)
        counts['no_direct'] += flags['no_direct']
        counts['no_videotree'] += flags['no_videotree']
        for k, v in flags['short'].items():
            counts['short_' + k] += v
        pools['kept'].append(len(kept)); pools['direct'].append(len(direct))
        for s in fsp.SELECTIONS:
            write(case / f'frames_{s}.json', rfs.frame_list(uid, chosen[s]))
            spreads[s].append(fsp.spread(chosen[s]))
        write(case / 'selection_plus.json', dict(kept_seconds=kept, direct_seconds=direct, flags=flags,
              chosen=chosen, parent_files={str(p): sha(p) for p in (src / 'selection.json', kept_file, direct_file)}))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json', 'qa_config.json'):
        shutil.copyfile(FRAME_SIM / name, out / name)
    mean = lambda rows, k: sum(r[k] for r in rows) / len(rows)
    summary = dict(counts=counts, mean_pool_seconds={k: sum(v) / len(v) for k, v in pools.items()},
                   mean_spread={s: {k: round(mean(v, k), 1) for k in v[0]} for s, v in spreads.items()})
    write(out / 'experiment.json', dict(
        version=fsp.VERSION, created_at=now(), entry=ENTRY, planned=len(ids), arms=list(fsp.ARMS),
        sources=dict(frame_sim=str(FRAME_SIM), replay=str(REPLAY)),
        similarity='reused from frame-sim (question text only, EVA-CLIP-8B, cosine with archived frame features)',
        script_pools='kept = all seconds of the archived SCRIPT/Q4+ kept rows (kept_time); direct = seconds of '
                     'rows labeled direct (direct_only)',
        frames='shown in time order, height 252, same frame note (with n = 16 or 24)',
        comparisons=[dict(group=g, a=a, b=b) for g, a, b in fsp.comparisons()],
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05 (Dev-300, all 500 also reported)',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'SCRIPT kept rows cover most of the clip, so script_sim16 is close to sim16'],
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
        print(json.dumps(rfs.report(out), indent=1))


if __name__ == '__main__':
    main()
