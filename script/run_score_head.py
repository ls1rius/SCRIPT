"""Trained scoring head replacing the prompted 0-9 scorer of ranked_rq (script_core/score_head.py).

  prepare   CPU. Training/validation questions from the EgoSchema full set (outside the 500 evaluation
            questions and their source videos), LaViLa rows, official-narration rows, reader inputs.
  supervise --shard i --shards n --gpu 0123   GPU worker: categories, rq rewrite, pseudo answer,
            block-ablation labels and frozen-Qwen features for its share of training/validation
            questions, plus features of its share of the 500 evaluation questions.
  train     GPU/CPU. Fit the MLP head on training questions, choose the epoch on validation questions.
  evaluate  GPU. Score the 500 with the head, same budget/ranking/reader as ranked_rq.
  report    CPU. Gold labels are read only here.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script import run_q4_reader_replay as base
from script import run_reader_calibration as calib
from script import run_rewrite_score_probe as rw
from script_core import frame_probe as fp
from script_core import observation_scores as score
from script_core import q4_narration_replay as narr
from script_core import query_rewrite as qr
from script_core import reader_calibration as rc
from script_core import score_head as sh
from script_core.q4_reader_replay import atomic_write as write, reader_input

read, sha, now = base.read, base.sha, base.now
ENTRY = 'script/run_score_head.py'
EGO = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema')
WORK = Path('/mnt/ssd2/hli/work/workdirs/VideoAgent')
OFFICIAL = WORK / 'ego4d-official-narrations' / 'narration.json'
NARR_REPLAY = WORK / 'ego4d-official-narrations' / 'reader-replay-500'
FRAME_PROBE = WORK / 'frame-probe-A-500-20261113-r1'
PARENTS = [WORK / f'R-lavila-rewrite-500-20261124-r{a}-s{b}' for a in (1, 2) for b in (0, 1, 2)]
VAL_FRACTION = 0.10
MIN_NARRATION_ROWS = 10
PRIMARY = ('ranked_head vs uniform on all 500 evaluation questions (no evaluation question or source video '
           'is used in training), >= 4 more correct and exact McNemar p < .05; Dev-300/Rest-200 reported')


def video_hash(video):
    return int(hashlib.sha256(video.encode()).hexdigest()[:8], 16) / 16 ** 8


def parent_results():
    found = {}
    for p in PARENTS:
        for uid in read(p / 'cohort.json'):
            if (p / 'runs' / uid / 'result.json').exists():
                if uid in found:
                    raise ValueError('Question published by two parents: ' + uid)
                found[uid] = p
    return found


# ---------------------------------------------------------------- prepare

def prepare(out):
    if out.exists():
        raise ValueError('Use a new directory')
    from transformers import AutoTokenizer
    published = parent_results()
    test_ids = [u for u in read(FRAME_PROBE / 'cohort.json') if u in published]
    if len(test_ids) != 500:
        raise ValueError('Parent rewrite run is not complete')
    cfg = read(PARENTS[0] / 'qa_config.json')
    tokenizer = AutoTokenizer.from_pretrained(cfg['models']['vlm'], local_files_only=True)
    limit = cfg['models']['max_input_tokens']
    clips = read(EGO / 'uid_to_ego4d.json')
    questions = {q['q_uid']: q for q in read(EGO / 'questions.json')}
    lavila = read(EGO / 'lavila_fullset.json')
    test_videos = {clips[u]['video_uid'] for u in test_ids}
    candidates = [u for u in sorted(questions) if u not in set(test_ids)]
    same_video = [u for u in candidates if clips[u]['video_uid'] in test_videos]
    pool = [u for u in candidates if clips[u]['video_uid'] not in test_videos]
    narrations = narr.load_official_narrations(OFFICIAL, {clips[u]['video_uid'] for u in pool} | test_videos)
    head = read(published[test_ids[0]] / 'cases' / test_ids[0] / 'original_qa.json')['head']

    # Reproduction checks on the evaluation questions (no labels used): the same builders rebuild
    # the archived LaViLa reader input and the official-narration reader input exactly.
    checks = Counter()
    for uid in test_ids:
        case = published[uid] / 'cases' / uid
        q, pool_input = read(case / 'question.json'), read(case / 'pool_input.json')
        original = sh.reader_original(uid, head, q['question'], q['options'])
        checks['lavila_input_rebuilt'] += reader_input(original, pool_input['rows']) == pool_input['final_input']
        clip = clips[uid]
        rows, _ = narr.narration_rows(narrations.get(clip['video_uid'], []), clip['starting_sec'], clip['ending_sec'],
                                      narr.PASSES['human_both'])
        archived = read(NARR_REPLAY / 'cases' / uid / 'arms' / 'human_both.json')
        checks['narration_input_rebuilt'] += reader_input(original, rows) == archived['final_input']
    if checks['lavila_input_rebuilt'] != 500 or checks['narration_input_rebuilt'] != 500:
        raise ValueError(f'Reader inputs of the evaluation questions are not reproduced: {dict(checks)}')

    out.mkdir(parents=True)
    excluded, train, val = {}, [], []
    stats = Counter()
    for uid in pool:
        q, clip = questions[uid], clips[uid]
        options = [q[f'option {i}'] for i in range(5)]
        if clip['ending_sec'] - clip['starting_sec'] != 180 or len(lavila.get(uid, [])) != 180:
            excluded[uid] = 'clip is not 180 captions'
            continue
        rows = sh.training_rows(lavila[uid])
        human, _ = narr.narration_rows(narrations.get(clip['video_uid'], []), clip['starting_sec'], clip['ending_sec'],
                                       narr.PASSES['human_both'])
        if len(human) < MIN_NARRATION_ROWS:
            excluded[uid] = f'{len(human)} narration rows'
            continue
        original = sh.reader_original(uid, head, q['question'], options)
        finals = dict(lavila=reader_input(original, rows), narration=reader_input(original, human),
                      question_only=reader_input(original, []))
        for name, final in finals.items():
            tokens = len(tokenizer.apply_chat_template([dict(role='system', content=final['head']),
                          dict(role='user', content=final['prompts'][0])], tokenize=True, add_generation_prompt=True))
            if tokens > limit:
                raise ValueError(f'Reader capacity exceeded: {uid} {name} {tokens}')
            stats[f'tokens_{name}'] += tokens
        split = 'val' if video_hash(clip['video_uid']) < VAL_FRACTION else 'train'
        (train if split == 'train' else val).append(uid)
        stats['rows'] += len(rows)
        stats['narration_rows'] += len(human)
        case = out / 'cases' / uid
        (case / 'arms').mkdir(parents=True)
        write(case / 'case.json', dict(question_id=uid, split=split, video_uid=clip['video_uid'],
              question=q['question'], options=options, original=original, rows=rows, narration_rows=human,
              blocks=sorted({sh.block_of(r) for r in rows})))
        write(case / 'arms' / 'question_only.json', dict(final_input=finals['question_only']))   # synthetic gates
    order = train + val
    random.Random(0).shuffle(order)          # balanced shards; each worker handles every n-th question
    write(out / 'cohort.json', order)
    write(out / 'splits.json', dict(train=train, val=val, test=test_ids))
    write(out / 'excluded.json', dict(same_source_video_as_evaluation=same_video, other=excluded))
    cfg['models'].update(cuda_allocator_limit_mib=base.POOL_MIB, cuda_physical_pool_mib=base.POOL_MIB)
    write(out / 'qa_config.json', cfg)
    n = len(order)
    write(out / 'experiment.json', dict(
        version=sh.VERSION, created_at=now(), entry=ENTRY,
        training=dict(train=len(train), val=len(val), excluded_same_video=len(same_video), excluded_other=len(excluded),
                      split='by source video, sha256 hash < 0.10 -> val',
                      mean_rows=stats['rows'] / n, mean_narration_rows=stats['narration_rows'] / n,
                      mean_tokens={k[7:]: v / n for k, v in stats.items() if k.startswith('tokens_')},
                      rows=f'LaViLa full-set captions, identical text merged inside {sh.BLOCK_SECONDS}s blocks',
                      categories='same Qwen, question only, yes/no log-prob per type, all types with yes > no '
                                 '(else the best); evaluation questions keep dataset categories',
                      rewrite='rq: query_rewrite.py unchanged, question only',
                      pseudo_answer='argmax of the same letter reader on official Ego4D narrations (both passes)',
                      label=f'drop of the pseudo answer log-prob when one {sh.BLOCK_SECONDS}s block of LaViLa rows is removed'),
        evaluation=dict(questions=500, parents=[str(p) for p in PARENTS],
                        unchanged='rq rewrites, rows, budgets (60% of evidence tokens), rank ties, reader',
                        reproduction_checks=dict(checks)),
        scorer=dict(model=cfg['models']['vlm'], frozen=True, prompt='observation_scores.PROMPT, unchanged windows',
                    feature=f'mean hidden state over each target row JSON object, layers {sh.LAYERS}',
                    head='LayerNorm -> Linear(.,256) -> GELU -> Dropout(.1) -> Linear(256,1)',
                    loss='ListNet over blocks (block score = mean row score), targets standardized per question'),
        primary=PRIMARY,
        cautions=['training captions come from the LaViLa full-set release; evaluation rows are the subset release '
                  'with Q4 scene-local merging (7% of same-second captions identical)',
                  'pseudo answers come from a reader that is ~79% correct on the evaluation questions',
                  'block labels measure removal from the full input, not usefulness inside a 60% budget',
                  'the 500 evaluation questions were analysed before; not a pristine holdout, but unused in training'],
        resource=dict(admission_mib=base.ADMISSION_MIB, physical_pool_mib=base.POOL_MIB),
        failure_policy='No automatic retry. Errors stop the worker and are kept.'))
    files = [x for folder in ('script', 'script_core') for x in (ROOT / folder).rglob('*')
             if x.is_file() and '__pycache__' not in x.parts and x.suffix in ('.py', '.cpp')]
    for f in files + [ROOT / n for n in ('model.py', 'prompts.py', 'util.py')]:
        dest = out / 'runtime' / f.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
    write(out / 'frozen_hashes.json', {str(x.relative_to(out)): sha(x) for x in out.rglob('*') if x.is_file()})
    write(out / 'queue_status.json', dict(state='prepared', at=now(), planned_train=len(train), planned_val=len(val),
                                          note='Not launched. GPU launch needs user confirmation.'))
    return dict(train=len(train), val=len(val), excluded_same_video=len(same_video), excluded_other=len(excluded),
                checks=dict(checks))


def verify(out):
    for rel, expected in read(out / 'frozen_hashes.json').items():
        if sha(out / rel) != expected:
            raise ValueError('Frozen file changed: ' + rel)


# ---------------------------------------------------------------- GPU worker

class Features:
    def __init__(self, scorer, torch):
        self.torch, self.model, self.tok = torch, scorer.qa.model, scorer.qa.tokenizer

    def window(self, request):
        torch = self.torch
        messages = score.messages(request)
        user = messages[1]['content']
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        base_at = text.index(user)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        if enc['input_ids'] != self.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True):
            raise ValueError('Offset tokenization differs from the chat template tokenization')
        ranges = sh.token_ranges(enc['offset_mapping'], base_at, sh.target_spans(user, request))
        ids = torch.tensor([enc['input_ids']], device=self.model.device)
        with torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True,
                             logits_to_keep=1)
        result = {}
        for sid, idx in ranges.items():
            pick = torch.tensor(idx, device=ids.device)
            result[sid] = torch.cat([out.hidden_states[layer][0, pick].float().mean(0) for layer in sh.LAYERS]).half().cpu()
        return result, len(enc['input_ids'])

    def question(self, question, rewrite, rows):
        windows = sh.scoring_windows(question, rewrite, rows)
        feats, tokens = {}, 0
        for w in windows:
            values, n = self.window(w)
            if feats.keys() & values.keys():
                raise ValueError('Row featurized twice')
            feats.update(values)
            tokens += n
        ids = [r['source_id'] for r in rows]
        if set(feats) != set(ids):
            raise ValueError('Features do not cover the rows')
        return ids, self.torch.stack([feats[i] for i in ids]), tokens


def category_margins(scorer, question):
    margins = {}
    k = len(scorer.yes)
    for c in qr.CATEGORIES:
        raw, _ = scorer.logprobs(sh.category_messages(question, c), [], scorer.yes + scorer.no)
        margins[c] = rc.logsumexp(raw[:k]) - rc.logsumexp(raw[k:])
    return margins


def feature_gate(out, features):
    """Synthetic check: feature extraction is deterministic and covers every target row."""
    rows = [dict(source_id=f'S{i}', text=t, intervals=[[i * 3, i * 3 + 1]], source_text='#C ' + t, body_offset=3)
            for i, t in enumerate(['C opens a door.', 'C picks a cup.', 'C opens a door.', 'C drinks water.'])]
    a, fa, _ = features.question('What does C drink?', 'Look for drinks.', rows)
    b, fb, _ = features.question('What does C drink?', 'Look for drinks.', rows)
    ok = dict(same_ids=a == b, identical=bool((fa == fb).all()), finite=bool(features.torch.isfinite(fa.float()).all()),
              width=int(fa.shape[1]), distinct_rows=bool((fa[0] != fa[1]).any()))
    passed = ok['same_ids'] and ok['identical'] and ok['finite'] and ok['distinct_rows']
    write(out / 'validation' / 'feature_gate.json', dict(at=now(), passed=passed, **ok))
    if not passed:
        raise RuntimeError('Feature gate failed')


def work(out, shard, shards):
    verify(out)
    folder = out / 'shards' / f's{shard}'
    if folder.exists():
        raise RuntimeError('Fresh worker refuses to repeat a shard')
    from script_core.physical_cuda_pool import ensure, status
    cfg = read(out / 'qa_config.json')
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    torch.set_num_threads(4)
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024 ** 2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    backend.call('prepare_vlm', {})
    sync = torch.cuda.synchronize
    folder.mkdir(parents=True)
    write(folder / 'setup.json', dict(at=now(), physical_pool=status(), pid=os.getpid()))
    if shard == 0:
        base.functional_gate(out, backend, sync)
        scorer = calib.Scorer(backend, torch)
        calib.scoring_gate(out, scorer)
        rw.rewrite_gate(out, backend, sync)
        features = Features(scorer, torch)
        feature_gate(out, features)
    else:
        _gate_copy(out, folder, backend, sync, torch)
        scorer = calib.Scorer(backend, torch)
        features = Features(scorer, torch)
    test = read(out / 'splits.json')['test']
    published = parent_results()
    items = [('train', u) for u in read(out / 'cohort.json')[shard::shards]] + [('test', u) for u in test[shard::shards]]
    for index, (kind, uid) in enumerate(items):
        write(folder / 'progress.json', dict(at=now(), state='running', question_id=uid, kind=kind, completed=index,
              planned=len(items), stage_started_unix=time.time(), hard_allowance_seconds=900, pid=os.getpid()))
        t0 = time.monotonic()
        dest = folder / 'runs' / uid
        dest.mkdir(parents=True)
        if kind == 'test':
            parent = published[uid]
            q = read(parent / 'cases' / uid / 'question.json')
            rows = read(parent / 'cases' / uid / 'pool_input.json')['rows']
            text = read(parent / 'runs' / uid / 'result.json')['rewrites']['rq']
            ids, feats, tokens = features.question(q['question'], text, rows)
            torch.save(dict(ids=ids, features=feats), dest / 'features.pt')
            write(dest / 'result.json', dict(question_id=uid, kind=kind, feature_tokens=tokens,
                                             seconds=time.monotonic() - t0, complete=True, at=now()))
            continue
        case = read(out / 'cases' / uid / 'case.json')
        margins = category_margins(scorer, case['question'])
        categories = sh.choose_categories(margins)
        request = qr.request(case['question'], categories)
        qr.validate_request('rewrite_question_only', request)
        text, rewrite_cost = rw.rewrite(backend, uid, 'rewrite_question_only', request, sync, dest / 'rewrite_rq.json')
        original = case['original']
        human = scorer.letters_of(reader_input(original, case['narration_rows']))
        pseudo = fp.argmax(human['normalized'])
        full = scorer.letters_of(reader_input(original, case['rows']))
        ablated = {}
        for b, rows in sh.ablation_sets(case['rows']).items():
            ablated[b] = scorer.letters_of(reader_input(original, rows))['normalized'][pseudo]
        ids, feats, tokens = features.question(case['question'], text, case['rows'])
        sync()
        torch.save(dict(ids=ids, features=feats), dest / 'features.pt')
        write(dest / 'result.json', dict(
            question_id=uid, kind=case['split'], category_margins=margins, categories=categories, rewrite=text,
            rewrite_cost=rewrite_cost, narration=human, pseudo_answer=pseudo,
            pseudo_confidence=math.exp(human['normalized'][pseudo]), full=full,
            full_pseudo_logprob=full['normalized'][pseudo], ablated_pseudo_logprob=ablated,
            drops=sh.drops(full['normalized'][pseudo], ablated),
            row_blocks={r['source_id']: sh.block_of(r) for r in case['rows']},
            feature_tokens=tokens, seconds=time.monotonic() - t0, complete=True, at=now()))
        print(json.dumps(dict(shard=shard, completed=index + 1, id=uid, seconds=round(time.monotonic() - t0, 1))), flush=True)
    write(folder / 'progress.json', dict(at=now(), state='complete', completed=len(items), planned=len(items),
                                         pid=os.getpid()))


def _gate_copy(out, folder, backend, sync, torch):
    """Shards > 0 repeat the reader functional gate into their own folder (no benchmark data)."""
    gate_dir = folder / 'gate'
    (gate_dir / 'cases').mkdir(parents=True)
    first = read(out / 'cohort.json')[0]
    shutil.copytree(out / 'cases' / first, gate_dir / 'cases' / first)
    write(gate_dir / 'cohort.json', [first])
    base.functional_gate(gate_dir, backend, sync)
    calib.scoring_gate(gate_dir, calib.Scorer(backend, torch))


def supervise(out, shard, shards, gpus, entry_args=None):
    from script.gpu_queue import acquire
    verify(out)
    tag = f'{entry_args[0]}' if entry_args else f's{shard}'
    control = out / 'control' / tag
    if control.exists():
        raise ValueError('Already launched; do not restart')
    control.mkdir(parents=True)
    policy = dict(preference=list(gpus), minimum_free_mib=base.ADMISSION_MIB, stable_observations=3)
    write(control / 'launch.json', dict(at=now(), pid=os.getpid(), command=sys.argv, resource_policy=policy))
    update = lambda state, **v: write(control / 'queue_status.json', dict(at=now(), state=state, controller_pid=os.getpid(), **v))
    args = entry_args or ['work', '--shard', str(shard), '--shards', str(shards)]
    progress_path = out / 'shards' / f's{shard}' / 'progress.json' if not entry_args else control / 'progress.json'
    try:
        update('waiting_for_gpu')
        with acquire(policy, lambda x: update('waiting_for_gpu', **x)) as (lease, _):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=lease['uuid'], VIDEOAGENT_GPU_LEASE=lease['reservation_id'],
                       VIDEOAGENT_PHYSICAL_CUDA_POOL='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                       TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1')
            with (control / 'worker.log').open('x') as log:
                with base.owned_process([sys.executable, '-u', str(ROOT / ENTRY), *args, '--out', str(out)],
                                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) as child:
                    started = time.time()
                    while child.poll() is None:
                        progress = read(progress_path) if progress_path.exists() else None
                        if progress and progress['state'] != 'complete':
                            if time.time() - progress['stage_started_unix'] > progress['hard_allowance_seconds']:
                                raise TimeoutError('Hard watchdog exceeded')
                            update('running', gpu=lease, worker_pid=child.pid, progress=progress)
                        elif not progress and time.time() - started > 1200:
                            raise TimeoutError('Loading/gates exceeded 1200 seconds')
                        time.sleep(5)
                    if child.returncode:
                        raise RuntimeError(f'Worker exited {child.returncode}; see worker.log')
        update('complete')
    except BaseException as e:
        write(control / 'failure.json', dict(at=now(), error=repr(e)))
        update('failed', error=repr(e))
        raise


# ---------------------------------------------------------------- train / evaluate / report

def collect(out):
    found = {}
    for folder in sorted((out / 'shards').glob('s*')):
        for run in (folder / 'runs').glob('*'):
            if (run / 'result.json').exists():
                if run.name in found:
                    raise ValueError('Question done twice: ' + run.name)
                found[run.name] = run
    return found


def train(out, epochs=30, seed=0):
    import torch
    verify(out)
    runs = collect(out)
    splits = read(out / 'splits.json')
    missing = [u for u in splits['train'] + splits['val'] + splits['test'] if u not in runs]
    if missing:
        raise ValueError(f'{len(missing)} questions not finished')
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def load(uid):
        r, f = read(runs[uid] / 'result.json'), torch.load(runs[uid] / 'features.pt')
        blocks = [r['row_blocks'][i] for i in f['ids']]
        targets = {int(b): v for b, v in r['drops'].items()}
        return dict(x=f['features'], blocks=blocks, targets=targets, weight=r['pseudo_confidence'])

    data = {s: [load(u) for u in splits[s]] for s in ('train', 'val')}
    data = {s: [d for d in v if len(d['targets']) > 1 and max(map(abs, d['targets'].values())) > 1e-4]
            for s, v in data.items()}
    width = data['train'][0]['x'].shape[1]
    head = sh.make_head(torch, width).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)

    def evaluate(items):
        head.eval()
        loss, rho = 0.0, []
        with torch.no_grad():
            for d in items:
                s = head(d['x'].to(device).float()).squeeze(-1)
                loss += float(sh.listwise_loss(torch, s, d['blocks'], d['targets']))
                per = {}
                for v, b in zip(s.tolist(), d['blocks']):
                    per.setdefault(int(b), []).append(v)
                keys = sorted(d['targets'])
                rho.append(sh.spearman([sum(per[k]) / len(per[k]) for k in keys], [d['targets'][k] for k in keys]))
        return dict(loss=loss / len(items), spearman=sum(rho) / len(rho))

    history, best = [], None
    order = list(range(len(data['train'])))
    for epoch in range(1, epochs + 1):
        write(out / 'control' / 'train' / 'progress.json', dict(at=now(), state='running', epoch=epoch, planned=epochs,
              stage_started_unix=time.time(), hard_allowance_seconds=3600))
        head.train()
        random.Random(seed + epoch).shuffle(order)
        for start in range(0, len(order), 16):
            opt.zero_grad()
            total = 0
            for i in order[start:start + 16]:
                d = data['train'][i]
                s = head(d['x'].to(device).float()).squeeze(-1)
                total = total + sh.listwise_loss(torch, s, d['blocks'], d['targets'], d['weight'])
            (total / len(order[start:start + 16])).backward()
            opt.step()
        row = dict(epoch=epoch, train=evaluate(data['train']), val=evaluate(data['val']))
        history.append(row)
        print(json.dumps(row), flush=True)
        if best is None or row['val']['spearman'] > best['val']['spearman']:
            best = row
            torch.save(head.state_dict(), out / 'head.pt')
    write(out / 'training.json', dict(at=now(), epochs=epochs, selected_epoch=best['epoch'], selection='validation '
          'mean Spearman between predicted block scores and block drops', best=best, history=history,
          questions=dict(train=len(data['train']), val=len(data['val'])), width=width, device=device))
    return best


def evaluate(out):
    """Score the 500 with the head and read the ranked_head input with the same reader."""
    verify(out)
    folder = out / 'evaluation'
    if folder.exists():
        raise RuntimeError('Evaluation already attempted')
    from script_core.physical_cuda_pool import ensure
    cfg = read(out / 'qa_config.json')
    ensure(cfg['models'])
    import torch
    from script_core.backend import LocalModels
    cap = int(cfg['models']['cuda_allocator_limit_mib']) * 1024 ** 2
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    backend = LocalModels(cfg)
    backend.call('prepare_vlm', {})
    sync = torch.cuda.synchronize
    folder.mkdir()
    base.functional_gate(out, backend, sync)
    scorer = calib.Scorer(backend, torch)
    _, processor = backend.load('vlm')
    width = read(out / 'training.json')['width']
    head = sh.make_head(torch, width)
    head.load_state_dict(torch.load(out / 'head.pt'))
    head.eval()
    runs, published = collect(out), parent_results()

    def count_tokens(final):
        messages = [dict(role='system', content=final['head']), dict(role='user', content=final['prompts'][0])]
        return len(processor.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    test = read(out / 'splits.json')['test']
    for index, uid in enumerate(test):
        write(out / 'control' / 'evaluate' / 'progress.json', dict(at=now(), state='running', question_id=uid,
              completed=index, planned=len(test), stage_started_unix=time.time(), hard_allowance_seconds=600))
        parent = published[uid]
        rows = read(parent / 'cases' / uid / 'pool_input.json')['rows']
        original = read(parent / 'cases' / uid / 'original_qa.json')
        prior = read(parent / 'runs' / uid / 'result.json')
        if index < 20:   # the unchanged ranking/budget path reproduces the parent ranked_rq selection
            again = score.fit_budget(original, rows, score.rank(rows, prior['levels']['rq']), prior['budget'], count_tokens)
            if [r['source_id'] for r in again[0]] != prior['selected']['ranked_rq']:
                raise RuntimeError('Ranking/budget path does not reproduce ranked_rq for ' + uid)
        f = torch.load(runs[uid] / 'features.pt')
        with torch.no_grad():
            values = head(f['features'].float()).squeeze(-1).tolist()
        scores = dict(zip(f['ids'], values))
        chosen = score.fit_budget(original, rows, score.rank(rows, scores), prior['budget'], count_tokens)
        letters = scorer.letters_of(chosen[1])
        write(folder / f'{uid}.json', dict(question_id=uid, scores=scores, selected=[r['source_id'] for r in chosen[0]],
              ranked_head=letters, budget=prior['budget'], tokens=chosen[2], at=now()))
    write(out / 'control' / 'evaluate' / 'progress.json', dict(at=now(), state='complete', completed=len(test),
                                                               planned=len(test)))


def report(out):
    published = parent_results()
    test = read(out / 'splits.json')['test']
    gold = read(FRAME_PROBE / 'evaluation_only.json')
    cohorts = read(FRAME_PROBE / 'cohorts.json')
    done = [u for u in test if (out / 'evaluation' / f'{u}.json').exists()]
    value = dict(updated_at=now(), version=sh.VERSION, primary=PRIMARY, planned=len(test), completed=len(done),
                 complete=len(done) == len(test))
    if done:
        pred = {a: {} for a in ('full', 'uniform', 'ranked_orig', 'ranked_rq', 'ranked_rqo', 'ranked_head')}
        overlap = []
        for u in done:
            prior = read(published[u] / 'runs' / u / 'result.json')
            mine = read(out / 'evaluation' / f'{u}.json')
            for a in pred:
                pred[a][u] = fp.argmax((mine if a == 'ranked_head' else prior)[a]['normalized'])
            overlap.append(len(set(mine['selected']) & set(prior['selected']['ranked_rq'])) / max(1, len(prior['selected']['ranked_rq'])))
        groups = dict(all=done, dev=[u for u in cohorts['dev'] if u in done], rest=[u for u in cohorts['rest'] if u in done])
        value['correct'] = {a: {g: sum(p[u] == int(gold[u]) for u in us) for g, us in groups.items()} for a, p in pred.items()}
        value['paired'] = {f'ranked_head__vs__{b}': {g: fp.compare(pred['ranked_head'], pred[b], us, gold)
                                                    for g, us in groups.items()}
                           for b in ('uniform', 'full', 'ranked_rq', 'ranked_orig', 'ranked_rqo')}
        value['selection_overlap_with_ranked_rq'] = sum(overlap) / len(overlap)
    training = out / 'training.json'
    if training.exists():
        value['training'] = {k: read(training)[k] for k in ('selected_epoch', 'best', 'questions')}
    write(out / 'report.json', value)
    return value


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('prepare', 'train', 'evaluate', 'report'):
        sub.add_parser(name).add_argument('--out', type=Path, required=True)
    w = sub.add_parser('work')
    w.add_argument('--out', type=Path, required=True); w.add_argument('--shard', type=int, required=True)
    w.add_argument('--shards', type=int, required=True)
    s = sub.add_parser('supervise')
    s.add_argument('--out', type=Path, required=True); s.add_argument('--shard', type=int, default=0)
    s.add_argument('--shards', type=int, default=1); s.add_argument('--gpu', required=True)
    s.add_argument('--stage', choices=('work', 'train', 'evaluate'), default='work')
    a = ap.parse_args()
    if a.cmd == 'prepare':
        print(json.dumps(prepare(a.out)))
    elif a.cmd == 'work':
        work(a.out, a.shard, a.shards)
    elif a.cmd == 'train':
        print(json.dumps(train(a.out)))
    elif a.cmd == 'evaluate':
        evaluate(a.out)
    elif a.cmd == 'report':
        print(json.dumps({k: v for k, v in report(a.out).items() if k in ('completed', 'correct', 'paired')})[:4000])
    else:
        supervise(a.out, a.shard, a.shards, list(a.gpu), None if a.stage == 'work' else [a.stage])


if __name__ == '__main__':
    main()
