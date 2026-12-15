"""What makes human narrations good? Ablate the official Ego4D narrations (human_both rows), 7B reader, text only.

Every arm is rebuilt from the human_both rows with the unchanged reader input builder
(script_core.q4_reader_replay.reader_input); rebuilding the full rows must reproduce the archived human_both
final input exactly (checked per question at prepare). Letter scoring, 7B through run_reader_32b.Reader32.

Arms:
  human            all rows (anchor; reader-narration-7b scored 397/500)
  every2/4/8       keep rows 0, k, 2k, ... in time order (density)
  shuffle_time     rows in a random order (seed = question id), intervals kept
  shuffle_notime   rows in a random order, every interval replaced by [0, 1] (no order, no time)
  c_only           drop rows whose source starts with '#O' (other people's actions)
  o_only_removed_count is reported (how many rows that drops)

  prepare / supervise --gpu 0123 / report
"""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_narration as narr
from script import run_frame_clean as clean
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_narration_ablation.py'
VERSION = 'narration-ablation-7b-v1'
NARR = narr.NARR
ORIGINAL = clean.WORK / 'caption-32b-500-20261129-r5'          # original_qa.json per question (from plan C)
ANCHOR = clean.WORK / 'reader-narration-7b-500-20261128-r1'
ARMS = ('human', 'every2', 'every4', 'every8', 'shuffle_time', 'shuffle_notime', 'c_only')


def ablate(rows, uid):
    out = dict(human=rows)
    for k in (2, 4, 8):
        out[f'every{k}'] = rows[::k]
    rnd = random.Random(uid)
    shuffled = list(rows)
    rnd.shuffle(shuffled)
    out['shuffle_time'] = shuffled
    out['shuffle_notime'] = [dict(r, intervals=[[0, 1]]) for r in shuffled]
    out['c_only'] = [r for r in rows if not r['source_text'].startswith('#O')]
    return out


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(NARR / 'cohort.json')
    out.mkdir(parents=True)
    stats = {a: [] for a in ARMS}
    empty_c_only = 0
    for uid in ids:
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        human = read(NARR / 'cases' / uid / 'arms' / 'human_both.json')
        original = read(ORIGINAL / 'cases' / uid / 'original_qa.json')
        if pc.reader_input(original, human['rows']) != human['final_input']:
            raise ValueError('Rebuild differs from archived human_both for ' + uid)
        arms = ablate(human['rows'], uid)
        if not arms['c_only']:
            arms['c_only'] = human['rows'][:0]
            empty_c_only += 1
        for a, rows in arms.items():
            write(case / 'arms' / f'{a}.json', dict(arm=a, rows=rows, final_input=pc.reader_input(original, rows)))
            stats[a].append(len(rows))
    for name in ('cohorts.json', 'evaluation_only.json', 'cohort.json'):
        shutil.copyfile(NARR / name if name == 'cohort.json' else r32.PARENT / name, out / name)
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, model='7b', planned=len(ids), arms=list(ARMS),
        mean_rows={a: sum(v) / len(v) for a, v in stats.items()}, c_only_empty=empty_c_only,
        anchor=str(ANCHOR) + ' [human]', narration_source=str(NARR),
        cautions=['EgoSchema questions were generated from these narrations; a ceiling probe, not deployable',
                  'the 500 questions were analysed before; diagnostic, not an unseen holdout'],
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), mean_rows={a: round(sum(v) / len(v), 1) for a, v in stats.items()},
                c_only_empty=empty_c_only)


def work(out):
    clean.verify(out)
    narr.configure('7b')
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    t0 = time.monotonic()
    reader = r32.Reader32()
    torch = reader.torch
    reserved = narr.reserve_headroom(torch, r32.LEASE_MIB)
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), load_seconds=time.monotonic() - t0, reserved_mib=reserved))
    ids = read(out / 'cohort.json')
    prior = read(ANCHOR / 'shards' / 's0' / 'runs' / ids[0] / 'scores.json')['human']
    a0 = reader.letters_of(read(out / 'cases' / ids[0] / 'arms' / 'human.json')['final_input'], [], [])
    diff = max(abs(x - y) for x, y in zip(a0['raw'], prior['raw']))
    ok = diff < 0.1 and rc.argmax(a0['normalized']) == rc.argmax(prior['normalized'])
    write(folder / 'gate.json', dict(at=now(), passed=ok, anchor_diff=diff))
    if not ok:
        raise RuntimeError('Anchor gate failed')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        value = dict(question_id=uid)
        s = time.monotonic()
        for a in ARMS:
            value[a] = reader.letters_of(read(out / 'cases' / uid / 'arms' / f'{a}.json')['final_input'], [], [])
        value.update(seconds=time.monotonic() - s, complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids),
                                         pid=os.getpid()))


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        value['anchor_agreement'] = sum(pred['human'][u] == rc.argmax(
            read(ANCHOR / 'shards' / 's0' / 'runs' / u / 'scores.json')['human']['normalized']) for u in ids)
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        value['comparisons'] = []
        for a in ARMS[1:]:
            r = {g: paired(pred[a], pred['human'], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=f'{a} vs human', **r))
        r = {g: paired(pred['shuffle_notime'], pred['shuffle_time'], us, gold) for g, us in groups.items()}
        value['comparisons'].append(dict(name='shuffle_notime vs shuffle_time', **r))
        value['mean_tokens'] = {a: sum(results[u][a]['tokens'] for u in ids) / len(ids) for a in ARMS}
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('prepare', 'report', 'work'):
        sub.add_parser(c).add_argument('--out', type=Path, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True)
    v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out), indent=1))
    elif a.cmd == 'work':
        work(out)
    elif a.cmd == 'supervise':
        narr.configure('7b')
        r32.ENTRY = ENTRY
        r32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
