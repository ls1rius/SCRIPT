"""Question-guided dense notes: the 32B reader watches 4 x 12 extra frames and writes notes, then answers.

observe-then-answer wrote notes from the same 16 frames the reader answers with (no new information; no gain),
yet those ~50-word question-aware notes alone scored 356/500. Here the notes come from more of the video:
the clip is cut into 4 segments of 45 s; for each, the model sees 12 uniform frames of that segment (height 364)
and the question (no options) and writes <= 100 new tokens of visible facts relevant to the question (greedy).
Scored arms (letter scoring, uniform 16 frames at height 364 as before):
  qonly+F_h364          anchor (must reproduce reader-32b-plus)
  dense+F               frames, then the four segment notes (labeled with their time range), then the prompt
  dense_only            the four notes and the prompt, no frames
Order: Rest-200 first, then Dev-300; report gives Rest comparisons as soon as Rest is complete.
Pre-registered: dense+F vs qonly+F_h364; Rest-200 >= 4 more correct and exact McNemar p < .05.
  prepare / supervise --gpu 0123 / report
"""
import argparse, json, os, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_32b_plus as plus
from script import run_reader_narration as narr
from script import run_caption_32b as c32
from script import run_observe_answer as oa
from script import run_frame_sim as rfs
from script import run_frame_clean as clean
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_dense_notes.py'
VERSION = 'dense-question-notes-32b-v1'
PARENT = r32.PARENT
PLUS = clean.WORK / 'reader-32b-plus-500-20261128-r1'
SEGMENTS, PER_SEGMENT, SECONDS, MAX_NEW = 4, 12, 180, 100
PROMPT = ('These frames come from one part (seconds {a} to {b}) of an egocentric (first-person) video recorded by the '
          'camera wearer, who is called C. Each frame is labeled with its time in seconds.\n'
          'Question about the whole video: {question}\n'
          'Do not answer the question. Write 2 to 4 short factual sentences describing what C and other people '
          'visibly do in this part that is relevant to the question. Name the objects and tools you can see. '
          'Describe only what is visible.')
ARMS = ('qonly+F_h364', 'dense+F', 'dense_only')


def segment_times():
    size = SECONDS // SEGMENTS
    return [(k * size, (k + 1) * size, [k * size + int((i + 0.5) * size / PER_SEGMENT) for i in range(PER_SEGMENT)])
            for k in range(SEGMENTS)]


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    cohorts = read(PARENT / 'cohorts.json')
    ids = list(cohorts['rest']) + list(cohorts['dev'])
    out.mkdir(parents=True)
    for uid in ids:
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        shutil.copyfile(PARENT / 'cases' / uid / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
        shutil.copyfile(PARENT / 'cases' / uid / 'frames_u16.json', case / 'frames_u16.json')
        q = read(PARENT / 'cases' / uid / 'question.json')
        write(case / 'segments.json', [dict(start=a, end=b, frames=rfs.frame_list(uid, ts),
                                            prompt=PROMPT.format(a=a, b=b, question=q['question']))
                                       for a, b, ts in segment_times()])
    for name in ('cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(PARENT / name, out / name)
    write(out / 'cohort.json', ids)
    write(out / 'experiment.json', dict(version=VERSION, created_at=now(), entry=ENTRY, model='32b', planned=len(ids),
          arms=list(ARMS), order='rest-200 first, then dev-300', prompt=PROMPT, max_new_tokens=MAX_NEW, greedy=True,
          segments=[dict(start=a, end=b, seconds=ts) for a, b, ts in segment_times()], frame_height=364,
          criterion='dense+F vs qonly+F_h364; Rest-200 >= 4 more correct and exact McNemar p < .05',
          cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                    'notes never see the options; the note writer and the reader are the same 32B model'],
          failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), segments=[ts for _, _, ts in segment_times()])


def work(out):
    clean.verify(out)
    narr.configure('32b')
    oa.MAX_NEW = MAX_NEW
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    leases = [int(x) for x in os.environ['VIDEOAGENT_LEASES_MIB'].split(',')]
    reader = r32.Reader32({i: f'{(m - c32.WEIGHT_MARGIN_MIB) // 1024}GiB' for i, m in enumerate(leases)}, device_map='sequential')
    reserved = [narr.reserve_headroom_one(reader.torch, i, m) for i, m in enumerate(leases)]
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), leases_mib=leases, reserved_mib=reserved))
    obs = oa.Observer(reader)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        final = read(case / 'arms' / 'question_only.json')['final_input']
        frames = read(case / 'frames_u16.json')
        imgs = plus.sized(frames, 364)
        value = dict(question_id=uid)
        s = time.monotonic()
        value['qonly+F_h364'] = obs.letters(final, frames, imgs)
        notes = []
        for seg in read(case / 'segments.json'):
            n = obs.notes(seg['prompt'], seg['frames'], plus.sized(seg['frames'], 364))
            notes.append(dict(start=seg['start'], end=seg['end'], **n))
        text = '\n'.join(f"Seconds {n['start']}-{n['end']}: {n['text']}" for n in notes)
        if index == 0:
            prior = read(PLUS / 'shards' / 's0' / 'runs' / uid / 'scores.json')['qonly+F_h364']
            d = max(abs(x - y) for x, y in zip(value['qonly+F_h364']['raw'], prior['raw']))
            gate = dict(anchor_reproduces=d < 0.1, notes_not_empty=all(len(n['text']) > 15 for n in notes))
            write(folder / 'gate.json', dict(at=now(), passed=all(gate.values()), checks=gate, anchor_diff=d, notes=notes,
                                             benchmark_accuracy_used=False))
            if not all(gate.values()):
                raise RuntimeError('Gate failed: ' + json.dumps(gate))
        value['dense+F'] = obs.letters(final, frames, imgs, text)
        value['dense_only'] = obs.letters(final, frames, [], text)
        value.update(notes=notes, seconds=time.monotonic() - s, complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results), complete=len(results) == len(ids),
                 rest_complete=all(u in results for u in cohorts['rest']))
    if results:
        rs = list(results.values())
        value['mean_seconds'] = sum(r['seconds'] for r in rs) / len(rs)
        value['unfinished_notes'] = sum(not n['finished'] for r in rs for n in r['notes'])
        value['mean_note_tokens'] = sum(n['output_tokens'] for r in rs for n in r['notes']) / len(rs)
    if value['rest_complete']:
        groups = dict(rest=cohorts['rest'])
        if value['complete']:
            groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(r[a]['normalized']) for u, r in results.items()} for a in ARMS}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        value['comparisons'] = []
        for a in ARMS[1:]:
            r = {g: paired(pred[a], pred['qonly+F_h364'], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=f'{a} vs qonly+F_h364', helps_on_rest=helps(r['rest']), **r))
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('prepare', 'report', 'work'):
        sub.add_parser(c).add_argument('--out', type=Path, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True); v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out), indent=1))
    elif a.cmd == 'work':
        work(out)
    elif a.cmd == 'supervise':
        narr.configure('32b'); c32.ENTRY = ENTRY; c32.MAX_PER_GPU_MIB = 90112; c32.SLACK_MIB = 4096
        c32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
