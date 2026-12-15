"""Freeze and run a reader-only replay that swaps machine captions for human narrations.

Same reader, same presentation and protocol as the Q4 reader replay. Only the
observations change: LaViLa captions (copied from the completed parent replay)
versus human Ego4D narrations of the same 180-second clip.

  prepare   CPU only. Builds and freezes every arm's exact reader input.
  verify    CPU only. Re-hash the frozen files.
  supervise Acquire one GPU lease and run `work`. Requires an explicit --gpu.
  report    CPU only. Gold labels are read here and nowhere else.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script_core import q4_narration_replay as core
from script_core import q4_reader_replay as parent_core
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_q4_narration_replay.py'
DATA = Path('/mnt/ssd1/public/VideoAgent/EgoSchema')


def prepare(out, parent, egoclip, mapping, recap=None, exclude=None, official=None):
    if out.exists():
        raise ValueError('Use a new replay directory')
    if official and recap:
        raise ValueError('Choose one narration source')
    if not read(parent / 'report.json').get('complete') or read(parent / 'progress.json')['state'] != 'complete':
        raise ValueError('Parent reader replay is not complete')
    base.verify(parent)
    from transformers import AutoTokenizer
    cfg = read(parent / 'qa_config.json')
    tokenizer = AutoTokenizer.from_pretrained(cfg['models']['vlm'], local_files_only=True)
    model_cfg = read(Path(cfg['models']['vlm']) / 'config.json')
    native = model_cfg.get('max_position_embeddings') or model_cfg.get('text_config', {}).get('max_position_embeddings')
    limit, reserve = cfg['models']['max_input_tokens'], cfg['models']['generation']['max_new_tokens']
    q4 = Path(read(parent / 'experiment.json')['parent'])
    same_reader = {name: sha(ROOT / name) == sha(q4 / 'runtime' / name) for name in base.READER_FILES}
    if not all(same_reader.values()):
        raise ValueError('Reader code differs from the frozen Q4 runtime: ' + str(same_reader))
    clips = read(mapping)
    parent_ids = read(parent / 'cohort.json')
    already = set(read(exclude / 'cohort.json')) if exclude else set()
    parent_ids = [u for u in parent_ids if u not in already]
    wanted = {clips[u]['video_uid'] for u in parent_ids}
    if official:
        files = [official]
        narrations = core.load_official_narrations(official, wanted)
        arms = {a: core.ARMS[a] for a in (*core.COPIED, 'human_both')}
        arms['human_both'] = 'Official Ego4D narrations of the clip, all available annotator passes interleaved by time'
        source_description = 'Official Ego4D Narrations export from Lab22'
    elif recap:   # VideoRecap release: both annotators together, no annotator identity
        files = sorted(recap.glob('clips_*.pkl'))
        narrations = core.load_recap(files, wanted)
        arms = {a: core.ARMS[a] for a in (*core.COPIED, 'human_both')}
        arms['human_both'] = 'Human Ego4D narrations of the clip (VideoRecap clip captions, annotators not separated)'
        source_description = 'VideoRecap Ego4D-HCap clip captions'
    else:
        files = [egoclip]
        narrations = core.load_narrations(egoclip, wanted)
        arms = dict(core.ARMS)
        source_description = 'EgoClip metadata (EgoVLP release)'
    passes_by_arm = {'human_both': core.PASSES['human_both']} if official else core.PASSES
    built, excluded = {}, {}
    for uid in parent_ids:
        clip = clips[uid]
        if clip['ending_sec'] - clip['starting_sec'] != 180:
            raise ValueError('Unexpected clip length: ' + uid)
        if recap:
            rows = {'human_both': core.recap_rows(narrations.get(clip['video_uid'], ()), clip['starting_sec'], clip['ending_sec'])}
        else:
            rows = {arm: core.narration_rows(narrations.get(clip['video_uid'], []), clip['starting_sec'],
                                             clip['ending_sec'], passes) for arm, passes in passes_by_arm.items()}
        if all(r for r, _ in rows.values()):
            built[uid] = rows
        else:
            excluded[uid] = {arm: len(r) for arm, (r, _) in rows.items()}
    if official and excluded:
        raise ValueError('Official narrations missing inside mapped clips: ' + ', '.join(excluded))
    ids = [u for u in parent_ids if u in built]
    out.mkdir(parents=True)
    meta, maxima, reference, aligned, shifted, other = {}, {}, {}, [], [], []
    parent_meta = read(parent / 'rows_meta.json')
    for index, uid in enumerate(ids):
        case = Path(read(parent / 'cases' / uid / 'binding.json')['parent_case'])
        original = read(case / 'original_qa.json')
        inputs, bound = {}, [case / 'original_qa.json', parent / 'cases' / uid / 'question.json']
        for arm in core.COPIED:
            source = parent / 'cases' / uid / 'arms' / (arm + '.json')
            value = read(source)
            if parent_core.reader_input(original, value['rows']) != value['final_input']:
                raise ValueError('Parent replay input cannot be rebuilt: ' + uid + ' ' + arm)
            inputs[arm] = (value['rows'], value['final_input'])
            bound.append(source)
        for arm, (rows, _) in built[uid].items():
            if [parent_core.start(r) for r in rows] != sorted(parent_core.start(r) for r in rows):
                raise ValueError('Narrations are not chronological: ' + uid)
            inputs[arm] = (rows, parent_core.reader_input(original, rows))
        # Sanity of the clip mapping: narrations should resemble the captions of
        # their own second more than a 60 s shift or another question's clip.
        machine = inputs['full180_time'][0]
        late = [dict(r, intervals=[[(r['intervals'][0][0] + 60) % 180, 0]]) for r in inputs['human_both'][0]]
        foreign = read(parent / 'cases' / ids[(index + 1) % len(ids)] / 'arms' / 'full180_time.json')['rows']
        aligned.append(core.overlap(inputs['human_both'][0], machine))
        shifted.append(core.overlap(late, machine))
        other.append(core.overlap(inputs['human_both'][0], foreign))
        meta[uid] = {}
        for arm in arms:
            rows, final = inputs[arm]
            if len(final['prompts']) != 1:
                raise ValueError('Reader needs one untruncated prompt')
            tokens = len(tokenizer.apply_chat_template([dict(role='system', content=final['head']),
                dict(role='user', content=final['prompts'][0])], tokenize=True, add_generation_prompt=True))
            if tokens > limit or tokens + reserve > native:
                raise ValueError(f'Reader capacity exceeded: {uid} {arm} {tokens}')
            if tokens > maxima.get(arm, dict(tokens=0))['tokens']:
                maxima[arm] = dict(tokens=tokens, question_id=uid)
            meta[uid][arm] = dict(rows=len(rows), input_tokens=tokens)
            write(out / 'cases' / uid / 'arms' / (arm + '.json'), dict(arm=arm, rows=rows, final_input=final))
        for arm in core.COPIED:
            if meta[uid][arm] != parent_meta[uid][arm]:
                raise ValueError('Copied arm differs from the parent replay: ' + uid + ' ' + arm)
        reference[uid] = {arm: str(read(parent / 'runs' / uid / (arm + '.json'))['selected_option']) for arm in core.COPIED}
        shutil.copyfile(parent / 'cases' / uid / 'question.json', out / 'cases' / uid / 'question.json')
        binding = dict(parent_replay=str(parent), q4_case=str(case),
            ego4d=clips[uid], narrations_skipped_tag_only={a: s for a, (_, s) in built[uid].items()},
            parent_files={str(p): sha(p) for p in bound})
        if official:
            source_ids = {r['source_id'] for r in built[uid]['human_both'][0]}
            binding['official_rows_by_pass'] = {
                name: sum(sid.startswith(f'H{name[-1]}_') for sid in source_ids)
                for name in core.PASSES['human_both']
            }
        write(out / 'cases' / uid / 'binding.json', binding)
    mean = lambda values: sum(v for v in values if v is not None) / max(1, sum(v is not None for v in values))
    alignment = dict(same_second=mean(aligned), shifted_60_seconds=mean(shifted), another_clip=mean(other),
                     measure='mean Jaccard word overlap, human narration vs LaViLa caption of its second')
    if not alignment['same_second'] > alignment['shifted_60_seconds'] > alignment['another_clip']:
        raise ValueError('Clip mapping sanity check failed: ' + json.dumps(alignment))
    write(out / 'qa_config.json', cfg)
    write(out / 'cohort.json', ids)
    groups = read(parent / 'cohorts.json')
    write(out / 'cohorts.json', {'original300_covered': [u for u in groups['original300'] if u in built],
        'additional200_covered': [u for u in groups['additional200'] if u in built], 'all_covered': ids})
    gold = read(parent / 'evaluation_only.json')
    write(out / 'evaluation_only.json', {u: gold[u] for u in ids})
    write(out / 'reference_parent_replay.json', reference)
    write(out / 'rows_meta.json', meta)
    write(out / 'excluded.json', excluded)
    n = len(ids)
    write(out / 'experiment.json', dict(version=core.VERSION, created_at=now(), planned=n, arms=arms,
        baselines=core.BASELINES, parent=str(parent), parent_report_sha256=sha(parent / 'report.json'),
        narration_source=dict(files={str(f): sha(f) for f in files}, mapping=str(mapping), mapping_sha256=sha(mapping),
            description=source_description +
                        ': human Ego4D narrations with timestamps; clip mapping from the official EgoSchema repository',
            already_run_elsewhere=str(exclude) if exclude else None,
            license_note=('Official narration text is subject to the Ego4D data license.' if official else
                          'Narration text is Ego4D content; diagnostic use only until the Ego4D license is in place.')),
        coverage=dict(candidate_questions=len(parent_ids), covered=n, excluded=len(excluded),
            rule='a question is included only if every narration arm has at least one narration inside its clip'),
        reader=dict(operation=parent_core.READER_OPERATION, presentation='compact SCRIPT view',
            protocol='strict constrained "prediction: <letter>"', model=cfg['models']['vlm'],
            decoding='greedy', call_cap_seconds=base.CALL_CAP_SECONDS),
        model_calls='final reader only',
        resource=dict(admission_mib=base.ADMISSION_MIB, physical_pool_mib=base.POOL_MIB, maximum_model_workers=1),
        evaluation_scope='Covered subset of the public labeled 500, used repeatedly; diagnostic, not an unseen holdout.',
        interpretation_limits=[
            'human narrations are what annotators wrote while watching; they are an upper reference for caption quality, '
            'not something a system can produce',
            ('the official narration arm includes whichever annotator passes are available in the mapped clip'
             if official else 'coverage depends on the public narration source; excluded questions are not a random sample'),
            'a narration has one timestamp and is shown in the 1-second cell containing it',
            'EgoSchema questions were written from these narrations, so narration arms may be favoured',
            'the reader header still calls the rows sampled observations; presentation is unchanged on purpose'],
        failure_policy='No automatic retry. Any invalid generation or runtime error stops the run and is kept.',
        automatic_retry=False, q6_resumed=False))
    files = [p for folder in ('script', 'script_core') for p in (ROOT / folder).rglob('*')
             if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py', '.cpp')]
    files += [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]
    for source in files:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    write(out / 'validation' / 'prepare_audit.json', dict(at=now(), passed=True, questions=n,
        reader_code_same_as_q4_runtime=same_reader, clip_mapping_sanity=alignment,
        capacity=dict(maxima=maxima, configured=limit, native=native, output_reserve=reserve),
        per_arm={a: dict(mean_rows=sum(meta[u][a]['rows'] for u in ids) / n,
                         mean_input_tokens=sum(meta[u][a]['input_tokens'] for u in ids) / n,
                         min_rows=min(meta[u][a]['rows'] for u in ids)) for a in arms},
        tag_only_narrations_skipped=sum(s for u in ids for _, s in built[u].values()),
        checks='copied arms rebuild to the parent replay bytes and token counts; narrations literal, chronological, '
               'inside the mapped clip; clip mapping sanity; reader capacity; no model call'))
    manifest = {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file()}
    write(out / 'frozen_hashes.json', manifest)
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=n,
                                          note='Not launched. Launch needs an explicit GPU choice.'))
    return dict(out=str(out), frozen_files=len(manifest), questions=n, excluded=len(excluded),
                reader_calls=n * len(arms), clip_mapping_sanity=alignment)


def report(out):
    arms = read(out / 'experiment.json')['arms']
    cohorts, results = read(out / 'cohorts.json'), base.collect(out, arms)
    gold, reference, meta = read(out / 'evaluation_only.json'), read(out / 'reference_parent_replay.json'), read(out / 'rows_meta.json')
    optional = lambda name: read(out / name) if (out / name).exists() else None
    value = dict(updated_at=now(), version=core.VERSION, baselines=core.BASELINES,
        groups={name: core.summarize(results, ids, gold, reference, meta, arms) for name, ids in cohorts.items()},
        setup=optional('setup.json'), functional_gate=optional('validation/functional_gate.json'),
        failure=optional('failure.json'),
        experiment={k: read(out / 'experiment.json')[k] for k in ('coverage', 'evaluation_scope', 'interpretation_limits')})
    value['complete'] = value['groups']['all_covered']['complete']
    write(out / 'report.json', value)
    return dict(complete=value['complete'], completed=value['groups']['all_covered']['completed'],
                arms={a: v['correct'] for a, v in value['groups']['all_covered']['arms'].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parent', type=Path, default=ROOT / 'workdirs/Q4-reader-replay-500-20261112-r1')
    p.add_argument('--egoclip', type=Path, default=DATA / 'egoclip_metadata/egoclip.csv')
    p.add_argument('--mapping', type=Path, default=DATA / 'egoschema/uid_to_ego4d.json')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--recap', type=Path, help='VideoRecap clip-caption directory; replaces EgoClip as the narration source')
    source.add_argument('--official-narrations', type=Path, help='official Ego4D narration.json export')
    p.add_argument('--exclude', type=Path, help='narration replay root whose questions are skipped here')
    p.add_argument('--gpu', choices=['0', '1', '2', '3'], help='required for supervise; no default GPU')
    a = p.parse_args()
    out = a.out.resolve()
    if a.command == 'prepare':
        value = prepare(out, a.parent.resolve(), a.egoclip, a.mapping, a.recap, a.exclude.resolve() if a.exclude else None,
                        official=a.official_narrations.resolve() if a.official_narrations else None)
    elif a.command == 'verify':
        base.verify(out)
        value = dict(verified=True)
    elif a.command == 'report':
        value = report(out)
    elif a.command == 'supervise':
        if a.gpu is None:
            p.error('supervise needs an explicit --gpu')
        value = base.supervise(out, a.gpu, entry=ENTRY, summarize=report)
    else:
        value = base.work(out, read(out / 'experiment.json')['arms'])
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
