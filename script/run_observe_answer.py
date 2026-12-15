"""Observe, then answer: the reader first writes notes about the frames, then answers with the notes attached.

Every run so far scored the answer letter in one forward pass. Here the same model (7B or 32B, fixed at prepare)
looks at the uniform 16 frames (height 364) and writes notes, greedy, <= 160 new tokens:
  notes_q    sees the question only (no options): visible facts relevant to the question, no answer
  notes_o    sees the question and the five options: one short visible-evidence remark per option, no final answer
Scored arms (letter scoring as in run_reader_32b; question-only reader prompt, frames as usual):
  qonly+F_h364         anchor (no notes; must reproduce reader-tta for 7B / reader-32b-plus for 32B)
  notes_q+F            frames, then "Notes written while watching the frames:" + notes_q, then the prompt
  notes_o+F            same with notes_o
  notes_q_only         no frames, notes_q + the prompt (how much the notes carry by themselves)
Pre-registered: notes_q+F and notes_o+F vs the anchor; helps = Rest-200 >= 4 more correct and McNemar p < .05.

  prepare --model 7b|32b / supervise --gpu 0123 / report
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_reader_32b as r32
from script import run_reader_32b_plus as plus
from script import run_reader_narration as narr
from script import run_caption_32b as c32
from script import run_frame_clean as clean
from script_core import frame_probe as fp
from script_core import reader_calibration as rc
from script_core.frame_clean import paired, helps
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = r32.read, r32.sha, r32.now
ENTRY = 'script/run_observe_answer.py'
VERSION = 'observe-then-answer-v1'
PARENT = r32.PARENT
MAX_NEW = 160
NOTES_HEAD = 'Notes written while watching the frames:'
PROMPT_Q = ('These frames come from an egocentric (first-person) video recorded by the camera wearer, who is called C. '
            'Each frame is labeled with its time in seconds.\nQuestion about the video: {question}\n'
            'Do not answer the question. Write 3 to 6 short factual sentences describing what C and other people '
            'visibly do in these frames that is relevant to the question. Name the objects and tools you can see. '
            'Describe only what is visible.')
PROMPT_O = ('These frames come from an egocentric (first-person) video recorded by the camera wearer, who is called C. '
            'Each frame is labeled with its time in seconds.\nQuestion about the video: {question}\nOptions:\n{options}\n'
            'Do not give a final answer. For each option, write one short sentence saying what in the frames supports '
            'it or contradicts it. Start each sentence with the option letter. Describe only what is visible.')
ARMS = ('qonly+F_h364', 'notes_q+F', 'notes_o+F', 'notes_q_only')
ANCHORS = {'7b': (plus.TTA, 'qonly+u16_h364'), '32b': (clean.WORK / 'reader-32b-plus-500-20261128-r1', 'qonly+F_h364')}


def prepare(out, model):
    if out.exists():
        raise ValueError('Use a new directory')
    ids = read(PARENT / 'cohort.json')
    out.mkdir(parents=True)
    for uid in ids:
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        shutil.copyfile(PARENT / 'cases' / uid / 'arms' / 'question_only.json', case / 'arms' / 'question_only.json')
        shutil.copyfile(PARENT / 'cases' / uid / 'frames_u16.json', case / 'frames_u16.json')
        q = read(PARENT / 'cases' / uid / 'question.json')
        opts = q['options'] if isinstance(q['options'], list) else list(q['options'].values())
        if len(opts) != 5:
            raise ValueError('Expected five options for ' + uid)
        write(case / 'notes_prompts.json', dict(
            notes_q=PROMPT_Q.format(question=q['question']),
            notes_o=PROMPT_O.format(question=q['question'],
                                    options='\n'.join(f'{l}: {o}' for l, o in zip('ABCDE', opts)))))
    for name in ('cohort.json', 'cohorts.json', 'evaluation_only.json'):
        shutil.copyfile(PARENT / name, out / name)
    write(out / 'experiment.json', dict(
        version=VERSION, created_at=now(), entry=ENTRY, model=model, planned=len(ids), arms=list(ARMS),
        prompts=dict(notes_q=PROMPT_Q, notes_o=PROMPT_O, notes_head=NOTES_HEAD), max_new_tokens=MAX_NEW, greedy=True,
        anchor=f'{ANCHORS[model][0]} [{ANCHORS[model][1]}]',
        criterion='notes_q+F / notes_o+F vs anchor; Rest-200 >= 4 more correct and exact McNemar p < .05',
        cautions=['the 500 questions were analysed before; diagnostic, not an unseen holdout',
                  'notes_o sees the options while writing (rationalisation risk); notes_q never sees them'],
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned=len(ids)))
    return dict(questions=len(ids), model=model)


class Observer:
    def __init__(self, reader):
        self.r = reader

    def _frames(self, frames):
        content = []
        for f in frames:
            content += [{'type': 'text', 'text': f"Frame at {f['time']}s:"}, {'type': 'image'}]
        return content

    def notes(self, prompt, frames, images):
        torch, model, proc = self.r.torch, self.r.model, self.r.processor
        content = self._frames(frames) + [{'type': 'text', 'text': prompt}]
        text = proc.apply_chat_template([dict(role='user', content=content)], tokenize=False, add_generation_prompt=True)
        device = model.get_input_embeddings().weight.device
        enc = proc(text=[text], images=images, return_tensors='pt').to(device)
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=MAX_NEW)
        new = gen[0, enc.input_ids.shape[1]:].tolist()
        tok = proc.tokenizer
        eos = {tok.eos_token_id, tok.convert_tokens_to_ids('<|im_end|>')}
        return dict(text=tok.decode(new, skip_special_tokens=True).strip(), finished=any(t in eos for t in new),
                    input_tokens=int(enc.input_ids.shape[1]), output_tokens=len(new))

    def letters(self, final, frames, images, notes=None):
        """run_reader_32b.Reader32.letters_of with an optional notes block between the frames and the prompt."""
        torch, r = self.r.torch, self.r
        content = []
        if images:
            content.append({'type': 'text', 'text': fp.FRAME_NOTE.format(n=len(images))})
            content += self._frames(frames)
        if notes is not None:
            content.append({'type': 'text', 'text': f'{NOTES_HEAD}\n{notes}'})
        content.append({'type': 'text', 'text': final['prompts'][0]})
        messages = [dict(role='system', content=final['head']), dict(role='user', content=content)]
        text = r.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = r.processor(text=[text], images=images or None, return_tensors='pt')
        ids = torch.cat([enc.input_ids, torch.tensor([r.prefix], dtype=enc.input_ids.dtype)], dim=1)
        if ids.shape[1] > r32.MAX_INPUT:
            raise ValueError('Input exceeds capacity; no truncation')
        device = r.model.get_input_embeddings().weight.device
        kwargs = dict(input_ids=ids.to(device), attention_mask=torch.ones_like(ids).to(device), logits_to_keep=1)
        if images:
            kwargs.update(pixel_values=enc.pixel_values.to(device, dtype=r.model.dtype),
                          image_grid_thw=enc.image_grid_thw.to(device))
        with torch.inference_mode():
            out = r.model(**kwargs)
        logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        raw = [float(logp[i]) for i in r.letters]
        return dict(raw=raw, normalized=rc.renormalize(raw), tokens=int(ids.shape[1]))


def work(out):
    clean.verify(out)
    model = read(out / 'experiment.json')['model']
    narr.configure(model)
    folder = out / 'shards' / 's0'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat')
    folder.mkdir(parents=True)
    t0 = time.monotonic()
    if 'VIDEOAGENT_LEASES_MIB' in os.environ:
        leases = [int(x) for x in os.environ['VIDEOAGENT_LEASES_MIB'].split(',')]
        reader = r32.Reader32({i: f'{(m - c32.WEIGHT_MARGIN_MIB) // 1024}GiB' for i, m in enumerate(leases)},
                              device_map='sequential')
        reserved = [narr.reserve_headroom_one(reader.torch, i, m) for i, m in enumerate(leases)]
    else:
        reader = r32.Reader32()
        reserved = narr.reserve_headroom(reader.torch, r32.LEASE_MIB)
    write(folder / 'setup.json', dict(at=now(), pid=os.getpid(), model=model, load_seconds=time.monotonic() - t0,
                                      reserved_mib=reserved))
    obs = Observer(reader)
    ids = read(out / 'cohort.json')
    root, key = ANCHORS[model]
    for index, uid in enumerate(ids):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, completed=index,
                                             planned=len(ids), pid=os.getpid()))
        case = out / 'cases' / uid
        final = read(case / 'arms' / 'question_only.json')['final_input']
        frames = read(case / 'frames_u16.json')
        imgs = plus.sized(frames, 364)
        prompts = read(case / 'notes_prompts.json')
        value = dict(question_id=uid)
        s = time.monotonic()
        value['qonly+F_h364'] = obs.letters(final, frames, imgs)
        if index == 0:
            prior = read(next(iter(root.glob(f'shards/s*/runs/{uid}/scores.json'))))[key]
            d = max(abs(x - y) for x, y in zip(value['qonly+F_h364']['raw'], prior['raw']))
            again = obs.notes(prompts['notes_q'], frames, imgs)
        nq = obs.notes(prompts['notes_q'], frames, imgs)
        no = obs.notes(prompts['notes_o'], frames, imgs)
        if index == 0:
            gate = dict(anchor_reproduces=d < 0.1, notes_not_empty=len(nq['text']) > 20 and len(no['text']) > 20,
                        notes_repeatable=again['text'] == nq['text'])
            write(folder / 'gate.json', dict(at=now(), passed=all(gate.values()), checks=gate, anchor_diff=d,
                                             notes_q=nq, notes_o=no, benchmark_accuracy_used=False))
            if not all(gate.values()):
                raise RuntimeError('Gate failed: ' + json.dumps(gate))
        value['notes_q+F'] = obs.letters(final, frames, imgs, nq['text'])
        value['notes_o+F'] = obs.letters(final, frames, imgs, no['text'])
        value['notes_q_only'] = obs.letters(final, frames, [], nq['text'])
        value.update(notes_q=nq, notes_o=no, seconds=time.monotonic() - s, complete=True, at=now())
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        write(dest / 'scores.json', value)
        print(json.dumps(dict(completed=index + 1, id=uid, seconds=round(value['seconds'], 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids),
                                         pid=os.getpid()))


def report(out):
    exp = read(out / 'experiment.json')
    results = {read(f)['question_id']: read(f) for f in out.glob('shards/s0/runs/*/scores.json')}
    ids = read(out / 'cohort.json')
    value = dict(updated_at=now(), version=VERSION, model=exp['model'], planned=len(ids), completed=len(results),
                 complete=len(results) == len(ids))
    if results:
        rs = list(results.values())
        value['mean_seconds'] = sum(r['seconds'] for r in rs) / len(rs)
        value['unfinished_notes'] = {k: sum(not r[k]['finished'] for r in rs) for k in ('notes_q', 'notes_o')}
        value['mean_note_tokens'] = {k: sum(r[k]['output_tokens'] for r in rs) / len(rs) for k in ('notes_q', 'notes_o')}
    if value['complete']:
        cohorts, gold = read(out / 'cohorts.json'), read(out / 'evaluation_only.json')
        groups = dict(all=ids, dev=cohorts['dev'], rest=cohorts['rest'])
        pred = {a: {u: rc.argmax(results[u][a]['normalized']) for u in ids} for a in ARMS}
        root, key = ANCHORS[exp['model']]
        value['anchor_agreement'] = sum(pred['qonly+F_h364'][u] == rc.argmax(
            read(next(iter(root.glob(f'shards/s*/runs/{u}/scores.json'))))[key]['normalized']) for u in ids)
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
    p = sub.add_parser('prepare')
    p.add_argument('--out', type=Path, required=True); p.add_argument('--model', choices=('7b', '32b'), required=True)
    for c in ('report', 'work'):
        sub.add_parser(c).add_argument('--out', type=Path, required=True)
    v = sub.add_parser('supervise')
    v.add_argument('--out', type=Path, required=True); v.add_argument('--gpu', required=True)
    a = ap.parse_args()
    out = a.out.resolve()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(out, a.model), indent=1))
    elif a.cmd == 'work':
        work(out)
    elif a.cmd == 'supervise':
        model = read(out / 'experiment.json')['model']
        narr.configure(model)
        if model == '32b':
            c32.ENTRY = ENTRY
            c32.MAX_PER_GPU_MIB = 90112
            c32.supervise(out, list(a.gpu))
        else:
            r32.ENTRY = ENTRY
            r32.supervise(out, list(a.gpu))
    else:
        print(json.dumps(report(out), indent=1))


if __name__ == '__main__':
    main()
