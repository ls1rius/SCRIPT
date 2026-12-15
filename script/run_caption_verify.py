"""Verify LaViLa captions against the frames, then drop the lines the VLM rejects (correctness, not relevance).

Motivation (narration ablation): a few correct lines beat many wrong ones; SCRIPT filtered by question relevance,
which cannot remove wrong lines. Here every (caption line, second) unit of the LaViLa full180_time rows is
checked without the question: the 7B VLM sees the frames at seconds t-1, t, t+1 (height 252) and the line, and
answers yes / no to "does this caption correctly describe what happens?". margin = logsumexp(yes) - logsumexp(no).

Reader arms (7B, letter scoring, text only; rows rebuilt with the unchanged reader input builder; rebuilding all
units reproduces the archived full180_time input exactly, checked at prepare):
  full                all units
  ver{80,60,40}       per question, keep the units with the highest margin (that fraction of units)
  rnd{80,60,40}       the same number of units chosen at random (seed = question id)
  ver_pos             keep units with margin > 0
Pre-registered: the keep fraction q is chosen on Dev-300 by ver_q accuracy (ties -> larger q); on Rest-200
ver_q vs rnd_q and ver_q vs full; helps = Rest-200 >= 4 more correct and exact McNemar p < .05.

  prepare / supervise --gpu 0123 / report
"""
import argparse
import json
import math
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
from script import run_frame_sim as rfs
from script_core import q4_reader_replay as pc
from script_core import reader_calibration as rc
from script_core import frame_probe as fp
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_caption_verify.py'
VERSION = 'caption-verify-lavila-7b-v1'
SOURCE = clean.WORK / 'Q4-reader-replay-500-20261112-r1'        # full180_time rows (LaViLa, 1 s units)
ORIGINAL = clean.WORK / 'caption-32b-500-20261129-r5'           # original_qa.json per question
FRACTIONS = (80, 60, 40)
ARMS = ('full',) + tuple(f'ver{q}' for q in FRACTIONS) + tuple(f'rnd{q}' for q in FRACTIONS) + ('ver_pos',)
PROMPT = ('These frames come from an egocentric video recorded by the camera wearer, who is called C. '
          'Caption: "{text}"\nDoes this caption correctly describe what is happening in these frames? '
          'Answer yes or no.')


def units_of(rows):
    return [(i, s) for i, r in enumerate(rows) for s, _ in r['intervals']]


def rebuild(rows, keep):
    """keep: set of (row index, second) -> rows with only kept intervals (row dropped if none kept)."""
    out = []
    for i, r in enumerate(rows):
        iv = [[s, e] for s, e in r['intervals'] if (i, s) in keep]
        if iv:
            out.append(dict(r, intervals=iv))
    return out


def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(r32.PARENT / 'cohort.json')
    out.mkdir(parents=True)
    n_units = []
    for uid in ids:
        case = out / 'cases' / uid
        case.mkdir(parents=True)
        arm = read(SOURCE / 'cases' / uid / 'arms' / 'full180_time.json')
        original = read(ORIGINAL / 'cases' / uid / 'original_qa.json')
        if pc.reader_input(original, arm['rows']) != arm['final_input']:
            raise ValueError('Rebuild differs from archived full180_time for ' + uid)
        if any(e != s + 1 for r in arm['rows'] for s, e in r['intervals']):
            raise ValueError('Expected 1-second intervals for ' + uid)
        units = units_of(arm['rows'])
        n_units.append(len(units))
        seconds = sorted({s for _, s in units})
        write(case / 'frames.json', rfs.frame_list(uid, sorted({min(179, max(0, t + d)) for t in seconds for d in (-1, 0, 1)})))
        write(case / 'rows.json', dict(rows=arm['rows'], units=units))
        shutil.copyfile(ORIGINAL / 'cases' / uid / 'original_qa.json', case / 'original_qa.json')
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(r32.PARENT / name, out / name)
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, model='7b', planned=len(ids), arms=list(ARMS),
        prompt=PROMPT, frames='seconds t-1, t, t+1 (clipped), height 252, labeled "Frame at Ns:"',
        score='logsumexp(yes, Yes) - logsumexp(no, No) at the first answer position', question_used=False,
        mean_units=sum(n_units) / len(n_units), source=str(SOURCE),
        selection='keep fraction q chosen on Dev-300 by ver_q accuracy (ties -> larger q); reported on Rest-200',
        criterion='helps: Rest-200 >= 4 more correct and exact McNemar p < .05',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout'],
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), mean_units=round(sum(n_units) / len(n_units), 1))


class Verifier:
    def __init__(self, reader):
        self.r = reader
        tok = reader.processor.tokenizer
        encode = lambda s: tok.encode(s, add_special_tokens=False)
        self.yes, self.no = rc.word_token_ids(encode, rc.YES), rc.word_token_ids(encode, rc.NO)

    def margin(self, text, frames, images):
        torch, model, proc = self.r.torch, self.r.model, self.r.processor
        content = []
        for f in frames:
            content += [{'type': 'text', 'text': f"Frame at {f['time']}s:"}, {'type': 'image'}]
        content.append({'type': 'text', 'text': PROMPT.format(text=text)})
        prompt = proc.apply_chat_template([dict(role='user', content=content)], tokenize=False, add_generation_prompt=True)
        enc = proc(text=[prompt], images=images, return_tensors='pt')
        device = model.get_input_embeddings().weight.device
        with torch.inference_mode():
            out = model(input_ids=enc.input_ids.to(device), attention_mask=enc.attention_mask.to(device),
                        pixel_values=enc.pixel_values.to(device, dtype=model.dtype),
                        image_grid_thw=enc.image_grid_thw.to(device), logits_to_keep=1)
        logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        y = rc.logsumexp([float(logp[i]) for i in self.yes])
        n = rc.logsumexp([float(logp[i]) for i in self.no])
        return y - n


def selections(units, margins, uid):
    out = dict(full=set(units))
    order = sorted(range(len(units)), key=lambda k: (-margins[k], k))
    rnd = list(range(len(units)))
    random.Random(uid).shuffle(rnd)
    for q in FRACTIONS:
        n = max(1, round(len(units) * q / 100))
        out[f'ver{q}'] = {units[k] for k in order[:n]}
        out[f'rnd{q}'] = {units[k] for k in rnd[:n]}
    pos = {units[k] for k in range(len(units)) if margins[k] > 0}
    out['ver_pos'] = pos or {units[order[0]]}
    return out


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
    ver = Verifier(reader)
    # gate (no benchmark accuracy): a correct vs a wrong caption on the same frames of question 0
    ids = read(out / 'cohort.json')
    case0 = out / 'cases' / ids[0]
    frames0 = {f['time']: f for f in read(case0 / 'frames.json')}
    rows0 = read(case0 / 'rows.json')
    i0, s0 = rows0['units'][len(rows0['units']) // 2]
    fr = [frames0[min(179, max(0, s0 + d))] for d in (-1, 0, 1)]
    fr = list({f['time']: f for f in fr}.values())
    im = reader.images(fr)
    good = ver.margin(rows0['rows'][i0]['text'], fr, im)
    bad = ver.margin('C rides a horse across a sandy beach.', fr, im)
    again = ver.margin(rows0['rows'][i0]['text'], fr, im)
    gate = dict(absurd_caption_rejected=bad < 0, absurd_lower_than_source=bad < good, repeat_stable=abs(good - again) < 0.05)
    write(folder / 'gate.json', dict(at=now(), passed=all(gate.values()), checks=gate, good=good, bad=bad,
                                     text=rows0['rows'][i0]['text'], benchmark_accuracy_used=False))
    if not all(gate.values()):
        raise RuntimeError('Verifier gate failed')
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        frames = {f['time']: f for f in read(case / 'frames.json')}
        data = read(case / 'rows.json')
        rows, units = data['rows'], [tuple(u) for u in data['units']]
        cache = {}
        s = time.monotonic()
        margins = []
        for i, sec in units:
            fr = list({t: frames[t] for t in (min(179, max(0, sec + d)) for d in (-1, 0, 1))}.values())
            imgs = [cache.setdefault(f['time'], reader.images([f])[0]) for f in fr]
            margins.append(ver.margin(rows[i]['text'], fr, imgs))
        verify_seconds = time.monotonic() - s
        original = read(case / 'original_qa.json')
        value = dict(question_id=uid, margins=margins, verify_seconds=verify_seconds)
        s = time.monotonic()
        kept = {}
        for arm, keep in selections(units, margins, uid).items():
            final = pc.reader_input(original, rebuild(rows, keep))
            value[arm] = reader.letters_of(final, [], [])
            kept[arm] = len(keep)
        value.update(kept_units=kept, scoring_seconds=time.monotonic() - s, complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, units=len(units), verify_seconds=round(verify_seconds, 1))),
              flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids),
                                         pid=os.getpid()))


def report(out):
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if results:
        rs = list(results.values())
        value['mean_verify_seconds'] = sum(r['verify_seconds'] for r in rs) / len(rs)
        allm = [m for r in rs for m in r['margins']]
        value['margin_positive_fraction'] = sum(m > 0 for m in allm) / len(allm)
        value['mean_kept_units'] = {a: sum(r['kept_units'][a] for r in rs) / len(rs) for a in ARMS}
        value['mean_tokens'] = {a: sum(r[a]['tokens'] for r in rs) / len(rs) for a in ARMS}
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        value['correct'] = {a: {g: sum(pred[a][u] == int(gold[u]) for u in us) for g, us in groups.items()} for a in ARMS}
        best = max(FRACTIONS, key=lambda q: (value['correct'][f'ver{q}']['dev'], q))
        value['chosen_fraction_on_dev'] = best
        comps = [(f'ver{best} vs rnd{best} (chosen)', f'ver{best}', f'rnd{best}'),
                 (f'ver{best} vs full (chosen)', f'ver{best}', 'full'),
                 ('ver_pos vs full', 'ver_pos', 'full')]
        comps += [(f'ver{q} vs rnd{q}', f'ver{q}', f'rnd{q}') for q in FRACTIONS if q != best]
        value['comparisons'] = []
        for name, a, b in comps:
            r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
            value['comparisons'].append(dict(name=name, helps_on_rest=helps(r['rest']), **r))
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
