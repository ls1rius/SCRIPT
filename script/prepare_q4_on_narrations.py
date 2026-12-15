"""Prepare a SCRIPT (Q4 adaptive) run whose observations are human narrations.

Question answered: does SCRIPT's unit retention (filter, audit, reconsideration,
compact reader) help when the observations are accurate? Every narration of
the clip is already an opened source, so no scene navigation happens; the Q4
runner, prompts, budgets and readers are the unmodified ones.

Compare the Qplus arm with `human_both` of the narration reader replay, which
feeds the same narrations to the same reader without any filtering.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q_v4_experiment as runner
from script.scale_live_parallel_pool import read, write, sha, now, verify_manifest
from script_core import q_v4 as r

ARM = 'human_both'


def source(row):
    return dict(id=row['source_id'], text=row['source_text'], source_caption_ids=[row['source_id']],
                source_frame_ids=[], source_intervals=row['intervals'],
                source_type='human_narration', source_status='human_asserted')


def prepare(out, replay, q4, workers, gpus, exclude=None, allocator_mib=22528):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(replay / 'report.json')['complete'] or read(q4 / 'queue_status.json')['state'] != 'complete':
        raise ValueError('Parents are not complete')
    ids = read(replay / 'cohort.json')
    if exclude:   # continuation: questions already published by an earlier root are not repeated
        ids = [u for u in ids if not any((root / 'runs' / u / 'result.json').exists() for root in exclude)]
    gold = read(replay / 'evaluation_only.json')
    out.mkdir(parents=True)
    write(out / 'cohort.json', ids)
    write(out / 'evaluation_only.json', {u: gold[u] for u in ids})
    shutil.copy2(q4 / 'qa_expected_artifacts.json', out / 'qa_expected_artifacts.json')
    cfg = read(q4 / 'qa_config.json')
    cfg['models']['cuda_allocator_limit_mib'] = allocator_mib   # resource bound only; no method setting changes
    write(out / 'qa_config.json', cfg)
    rows_total = 0
    for uid in ids:
        case, origin = out / 'cases' / uid, q4 / 'cases' / uid
        case.mkdir(parents=True)
        arm = read(replay / 'cases' / uid / 'arms' / (ARM + '.json'))
        sources = [source(row) for row in arm['rows']]
        if r.views(sources) != [{k: row[k] for k in ('source_id', 'text', 'intervals')} for row in arm['rows']]:
            raise ValueError('Narration rows changed on the way into Q4: ' + uid)
        real = read(origin / 'archive.json')
        captions = [dict(id=s['id'], interval=s['source_intervals'][0], text=s['text']) for s in sources]
        # Real scene boundaries of this clip keep explicit-time regions comparable;
        # all narrations are already opened, so nothing is left to navigate to.
        scenes = [dict(id=x['id'], interval=x['interval'], description=x['description'],
                       caption_ids=[c['id'] for c in captions if x['interval'][0] <= c['interval'][0] < x['interval'][1]])
                  for x in real['scenes']]
        archive = dict(question_id=uid, scope=real['scope'], captions=captions, scenes=scenes,
                       inherited_N_budgeted_seconds=0,
                       parent_files={str(p): sha(p) for p in (origin / 'archive.json', replay / 'cases' / uid / 'arms' / (ARM + '.json'))})
        if r.available_scenes(archive, sources):
            raise ValueError('Unopened narration scene: ' + uid)
        for name in ('question.json', 'original_qa.json'):
            shutil.copy2(origin / name, case / name)
        write(case / 'sentences.json', sources)
        write(case / 'archive.json', archive)
        write(case / 'source_binding.json', dict(source=str(replay / 'cases' / uid), new_navigation=False,
              files={n: sha(case / n) for n in ('question.json', 'sentences.json', 'original_qa.json', 'archive.json')}))
        rows_total += len(sources)
    parent = read(q4 / 'experiment.json')
    write(out / 'experiment.json', dict(version=r.VERSION, plus_version=r.PLUS_VERSION, mode='adaptive', early_stop=True,
        primary_arm='Qplus', comparison_arms=['Q'], planned=len(ids), workers=workers,
        observations='human Ego4D narrations (both annotators) of each clip, from the narration reader replay arm ' + ARM,
        parent_replay=str(replay), parent_Q4=str(q4), model_methods_changed=False, training=False, adapter=None,
        navigation='none: every narration is an opened source from the first stage; scene archive is exhausted',
        max_new_caption_scenes=parent['max_new_caption_scenes'], q4_filter_batch=parent['q4_filter_batch'],
        contribution_labels={'direct': 'keep', 'context': 'keep', 'irrelevant': 'drop', 'uncertain': 'uncertain'},
        source_dependency_policy='no N dependency: narrations are given, not navigated',
        source_limitation='Human narrations are an upper reference for observation quality, not a system output; '
                          'EgoSchema questions were written from them. Navigation is not exercised.',
        evaluation_scope='399 EgoClip-covered questions of the public labeled 500; diagnostic, not an unseen holdout.',
        comparison='Qplus here versus the unfiltered ' + ARM + ' arm of the narration reader replay (same narrations, same reader)',
        continues=[str(root) for root in exclude] if exclude else None,
        resource_policy=dict(preference=gpus, minimum_free_mib=allocator_mib + 2048, maximum_utilization=100,
            stable_observations=3, admission_mode='memory_shared', allocator_limit_mib=allocator_mib),
        no_automatic_retries=True, q6_resumed=False, at=now()))
    for name in ('script', 'script_core'):
        shutil.copytree(ROOT / name, out / 'runtime' / name, ignore=shutil.ignore_patterns('__pycache__'))
    for path in ROOT.glob('*.py'):
        shutil.copy2(path, out / 'runtime' / path.name)
    (out / 'runs').mkdir()
    write(out / 'claims.json', {})
    write(out / 'validation/source_preflight.json', dict(passed=True, cases=len(ids), observations=rows_total,
          empty_source_cases=[], options_used_for_source_selection=False, at=now()))
    runner.capacity_preflight(out)
    write(out / 'frozen_hashes.json', {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()
          and p.name not in ('frozen_hashes.json', 'claims.json', 'report.json', 'queue_status.json')})
    verify_manifest(out)
    write(out / 'queue_status.json', dict(state='prepared', updated_at=now()))
    runner.build_report(out)
    return dict(out=str(out), questions=len(ids), observations=rows_total,
                capacity=read(out / 'validation/capacity_preflight.json')['maxima'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--replay', type=Path, default=ROOT / 'workdirs/Q4-narration-replay-399-20261112-r1')
    p.add_argument('--q4', type=Path, default=ROOT / 'workdirs/Q4-adaptive-500-20261105-r1')
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--gpus', nargs='+', required=True, choices=['0', '1', '2', '3'])
    p.add_argument('--exclude', type=Path, nargs='+', help='earlier roots of this experiment; their published questions are skipped')
    p.add_argument('--allocator-mib', type=int, default=22528)
    a = p.parse_args()
    print(json.dumps(prepare(a.out.resolve(), a.replay.resolve(), a.q4.resolve(), a.workers, a.gpus,
                             [x.resolve() for x in a.exclude] if a.exclude else None, a.allocator_mib), ensure_ascii=False))
