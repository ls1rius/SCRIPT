"""Reader-side calibration on the archived SCRIPT reader inputs (500 questions).

Scores only; no generation except the inherited reader functional gate. Per
question: letter log-probabilities with evidence (kept_time) and without
(question_only), and option-wise yes/no log-odds for each of the five options
with and without evidence. Selection rules and weights are in
script_core/reader_calibration.py and were fixed before any score was computed.

  prepare   CPU. Freezes inputs from the reader replay root.
  verify    CPU. Re-hash frozen files.
  supervise One GPU lease (explicit --gpu), runs `work`.
  report    CPU. Gold labels are read only here.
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
from script import run_q4_reader_replay as base
from script_core import reader_calibration as rc
from script_core.q4_reader_replay import atomic_write as write

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_reader_calibration.py'
SOURCE_ARMS = ('kept_time', 'question_only')
QUESTION_ALLOWANCE = 600      # seconds of forward passes per question before the hard watchdog


def prepare(out, parent):
    if out.exists():
        raise ValueError('Use a new directory')
    if not read(parent / 'report.json').get('complete'):
        raise ValueError('Parent replay is not complete')
    base.verify(parent)
    ids, cohorts = read(parent / 'cohort.json'), read(parent / 'cohorts.json')
    if sorted(cohorts['original300'] + cohorts['additional200']) != sorted(ids):
        raise ValueError('Dev/Rest split does not cover the cohort')
    out.mkdir(parents=True)
    archived = {}
    for uid in ids:
        source, case = parent / 'cases' / uid, out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        shutil.copyfile(source / 'question.json', case / 'question.json')
        for arm in SOURCE_ARMS:
            shutil.copyfile(source / 'arms' / (arm + '.json'), case / 'arms' / (arm + '.json'))
            rc.option_stem(read(case / 'arms' / (arm + '.json'))['final_input']['prompts'][0])   # fails early
        write(case / 'binding.json', dict(parent_replay=str(parent), parent_files={
            str(p): sha(p) for p in [source / 'question.json'] + [source / 'arms' / (a + '.json') for a in SOURCE_ARMS]}))
        archived[uid] = {a: str(read(parent / 'runs' / uid / (a + '.json'))['selected_option']) for a in SOURCE_ARMS}
    write(out / 'cohort.json', ids)
    write(out / 'cohorts.json', dict(dev=cohorts['original300'], rest=cohorts['additional200']))
    write(out / 'evaluation_only.json', read(parent / 'evaluation_only.json'))
    write(out / 'archived_answers.json', archived)
    shutil.copyfile(parent / 'qa_config.json', out / 'qa_config.json')
    write(out / 'experiment.json', dict(
        version=rc.VERSION, created_at=now(), planned=len(ids), parent=str(parent), source_arms=list(SOURCE_ARMS),
        scorers=dict(letters='log-probs of " A".." E" after the reader prefix "prediction:" on the exact archived reader input; renormalized over five letters',
                     optionwise='each option alone after the same observations and question; log P(yes|Yes) - log P(no|No) of the first token'),
        selection='argmax(evidence - w * question_only); w in 0.0..1.5 step 0.1 chosen on Dev-300 only (ties -> smaller w), reported on Rest-200',
        plain_reader='letters with w = 0 (argmax of the reader\'s own letter scores); every comparison is paired against it',
        success_criterion='On Rest-200 the selected method beats the plain reader by >= 4 questions (2pp) with exact McNemar p < .05',
        dev='original 300 (repeatedly analysed); rest = other 200 (also public, not an unseen holdout)',
        option_prompt=dict(head=rc.OPTION_HEAD, tail=rc.OPTION_TAIL),
        evaluation_scope='Public labeled questions; diagnostic, not an unseen holdout.',
        failure_policy='No automatic retry. Errors stop the run and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for source in files + [ROOT / name for name in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), completed=0, planned=len(ids)))
    return dict(out=str(out), questions=len(ids), dev=len(cohorts['original300']), rest=len(cohorts['additional200']))


class Scorer:
    """Last-position log-probs from the same model object the reader generates with."""

    def __init__(self, backend, torch):
        self.torch, self.backend = torch, backend
        self.qa = backend._m_model.qa            # set up by the reader functional gate
        encode = lambda s: self.qa.tokenizer.encode(s, add_special_tokens=False)
        self.prefix, self.letters = rc.letter_token_ids(encode)
        self.yes, self.no = rc.word_token_ids(encode, rc.YES), rc.word_token_ids(encode, rc.NO)
        self.limit = int(backend.cfg['models']['max_input_tokens'])

    def logprobs(self, final, suffix, wanted):
        torch, tok = self.torch, self.qa.tokenizer
        messages = [dict(role='system', content=final['head']), dict(role='user', content=final['prompts'][0])]
        encoded = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors='pt')
        ids = torch.cat([encoded.input_ids, torch.tensor([suffix], dtype=encoded.input_ids.dtype)], dim=1)
        if ids.shape[1] > self.limit:
            raise ValueError('Input exceeds configured capacity; no truncation')
        ids = ids.to(self.qa.model.device)
        with torch.inference_mode():
            out = self.qa.model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1)
        logp = torch.log_softmax(out.logits[0, -1].float(), dim=-1)
        return [float(logp[i]) for i in wanted], int(ids.shape[1])

    def letters_of(self, final):
        raw, n = self.logprobs(final, self.prefix, self.letters)
        return dict(raw=raw, normalized=rc.renormalize(raw), tokens=n)

    def options_of(self, final, options):
        rows = []
        for option in options:
            raw, n = self.logprobs(rc.option_input(final, option), [], self.yes + self.no)
            k = len(self.yes)
            rows.append(dict(margin=rc.logsumexp(raw[:k]) - rc.logsumexp(raw[k:]), raw=raw, tokens=n))
        return rows


def scoring_gate(out, scorer):
    """Synthetic check: letter argmax reproduces the generated answers of the reader gate; repeat is stable;
    option-wise prefers the option the evidence states. No benchmark accuracy is used."""
    gate = read(out / 'validation' / 'functional_gate.json')
    head = read(out / 'cases' / read(out / 'cohort.json')[0] / 'arms' / 'question_only.json')['final_input']['head']
    from script.controlled_memory_io import START, END
    from script_core import q4_reader_replay as core
    rows = [dict(source_id=f'S{i}', text='The person opens a door.', intervals=[[i, i + 1]],
                 source_text='#C The person opens a door.', body_offset=3) for i in range(6)]
    options = ['A door.', 'A book.', 'A bag.', 'A box.', 'A bottle.']
    letters = ''.join(f' {chr(65 + i)}: {o} \n' for i, o in enumerate(options))
    original = dict(query_id='functional', head=head, prompts=[
        'Here are a few examples. \nNone \n\n###\n\n' + START + 'placeholder' + END +
        ' What does the person open? \n Options: \n' + letters + '\n###\n\n The prediction, explanation, confidence is '
        "(please response in the format of 'prediction: \n explanation: \n confidence: \n '):"])
    with_rows, empty = core.reader_input(original, rows), core.reader_input(original, [])
    first, again, blank = scorer.letters_of(with_rows), scorer.letters_of(with_rows), scorer.letters_of(empty)
    optionwise = scorer.options_of(with_rows, options)
    generated = [int(x['selected_option']) for x in gate['calls']]
    checks = dict(
        letter_argmax_matches_generation=[rc.argmax(first['raw']), rc.argmax(again['raw']), rc.argmax(blank['raw'])] == generated,
        repeat_stable=max(abs(a - b) for a, b in zip(first['raw'], again['raw'])) < 1e-3,
        optionwise_prefers_stated_option=rc.argmax([x['margin'] for x in optionwise]) == 0)
    value = dict(at=now(), passed=all(checks.values()), checks=checks, letters=[first, again, blank],
                 optionwise=optionwise, generated=generated, benchmark_accuracy_used=False)
    write(out / 'validation' / 'scoring_gate.json', value)
    if not value['passed']:
        raise RuntimeError('Calibration scoring gate failed')


def work(out):
    base.verify(out)
    if (out / 'runs').exists():
        raise RuntimeError('Fresh worker refuses to repeat or skip already attempted questions')
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'qa_config.json')
    began = time.monotonic()
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024**2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    details = backend.call('prepare_vlm', {})
    torch.cuda.synchronize()
    write(out / 'setup.json', dict(at=now(), model_load_and_pool_seconds=time.monotonic() - began, details=details,
          physical_pool=status(), model=cfg['models']['vlm'], pid=os.getpid(), torch_version=torch.__version__))
    base.functional_gate(out, backend, torch.cuda.synchronize)
    scorer = Scorer(backend, torch)
    scoring_gate(out, scorer)
    ids = read(out / 'cohort.json')
    for index, uid in enumerate(ids):
        write(out / 'progress.json', dict(at=now(), state='running', question_id=uid, question_number=index + 1,
              completed=index, planned=len(ids), stage_started_unix=time.time(),
              hard_allowance_seconds=QUESTION_ALLOWANCE, pid=os.getpid()))
        case = out / 'cases' / uid
        options = read(case / 'question.json')['options']
        finals = {a: read(case / 'arms' / (a + '.json'))['final_input'] for a in SOURCE_ARMS}
        torch.cuda.synchronize()
        t0 = time.monotonic()
        value = dict(question_id=uid,
                     letters=dict(evidence=scorer.letters_of(finals['kept_time']), prior=scorer.letters_of(finals['question_only'])),
                     optionwise=dict(evidence=scorer.options_of(finals['kept_time'], options),
                                     prior=scorer.options_of(finals['question_only'], options)))
        torch.cuda.synchronize()
        value.update(seconds=time.monotonic() - t0, complete=True, at=now(),
                     peak_allocated_bytes=torch.cuda.max_memory_allocated())
        write(out / 'runs' / uid / 'scores.json', value)
        print(json.dumps(dict(at=now(), completed=index + 1, id=uid)), flush=True)
    write(out / 'progress.json', dict(at=now(), state='complete', completed=len(ids), planned=len(ids), pid=os.getpid()))


def scores_of(out):
    found = {}
    for uid in read(out / 'cohort.json'):
        path = out / 'runs' / uid / 'scores.json'
        if path.exists():
            s = read(path)
            found[uid] = dict(letters=dict(evidence=s['letters']['evidence']['normalized'], prior=s['letters']['prior']['normalized']),
                              optionwise={k: [x['margin'] for x in s['optionwise'][k]] for k in ('evidence', 'prior')},
                              seconds=s['seconds'])
    return found


def report(out):
    ids, cohorts = read(out / 'cohort.json'), read(out / 'cohorts.json')
    scores = scores_of(out)
    complete = len(scores) == len(ids)
    value = dict(updated_at=now(), planned=len(ids), completed=len(scores), complete=complete)
    if complete:
        gold = read(out / 'evaluation_only.json')
        archived = {u: v['kept_time'] for u, v in read(out / 'archived_answers.json').items()}
        value.update(rc.evaluate(scores, gold, cohorts['dev'], cohorts['rest'], archived))
        value['mean_seconds_per_question'] = sum(s['seconds'] for s in scores.values()) / len(scores)
        value['criterion'] = read(out / 'experiment.json')['success_criterion']
    write(out / 'report.json', value)
    return dict(complete=complete, completed=len(scores))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('command', choices=['prepare', 'verify', 'report', 'supervise', 'work'])
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--parent', type=Path, default=ROOT / 'workdirs/Q4-reader-replay-500-20261112-r1')
    a.add_argument('--gpu', choices=['0', '1', '2', '3'])
    x = a.parse_args()
    out = x.out.resolve()
    if x.command == 'prepare':
        value = prepare(out, x.parent.resolve())
    elif x.command == 'verify':
        base.verify(out)
        value = dict(verified=True)
    elif x.command == 'report':
        value = report(out)
    elif x.command == 'supervise':
        if x.gpu is None:
            a.error('supervise needs an explicit --gpu')
        value = base.supervise(out, x.gpu, entry=ENTRY, summarize=report)
    else:
        value = work(out)
    if value is not None:
        print(json.dumps(value, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
