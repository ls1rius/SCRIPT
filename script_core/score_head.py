"""Trained scoring head for observation rows (scheme R pipeline, only the scorer replaced).

Everything around the scorer stays as in R-lavila-query-rewrite-v2 (ranked_rq):
question + rq rewrite, scheme R windows, rank rows by score (ties: temporal rule),
60% evidence-token budget, chronological reading, same Qwen2.5-VL-7B letter reader.

Scorer: frozen Qwen2.5-VL-7B reads the unchanged scheme R scoring prompt of a window;
each target row is represented by the mean hidden state over its JSON object tokens
at two layers; a small MLP maps that to one real score. Only the MLP is trained.

Training data: EgoSchema full-set questions outside the 500 evaluation questions and
outside their source videos. No gold answers exist there, so the pseudo answer is what
the same reader picks from the official Ego4D narrations of the clip. The target of a
10-second block of LaViLa rows is how much removing it lowers the reader's log-prob of
the pseudo answer (all other rows kept).
"""
import json
import math
import re

from . import observation_scores as score
from . import query_rewrite as qr

VERSION = 'R-trained-score-head-v1'
BLOCK_SECONDS = 10
LAYERS = (20, 28)            # hidden_states indices (0 = embeddings, 28 = last layer of Qwen2.5-VL-7B)
READER_PREFIX = 'Here are a few examples. \nNone \n\n###\n\n'
READER_TAIL = ("\n###\n\n The prediction, explanation, confidence is "
               "(please response in the format of 'prediction: \n explanation: \n confidence: \n '):")
CATEGORY_PROMPT = """Decide which question types apply to a multiple-choice question about a first-person video.
The camera wearer is called C. Types:
{types}
Answer with yes or no: does the type below apply to the question?"""


# ---------- rows and reader inputs ----------

def training_rows(captions, block=BLOCK_SECONDS):
    """LaViLa 1-FPS captions -> reader rows. Identical text (after strip) is merged only inside the
    same `block`-second block, approximating the scene-local merging of the evaluation rows; with
    block = BLOCK_SECONDS every row lies in exactly one ablation block."""
    from .q_evidence import observation
    groups = {}
    for second, text in enumerate(captions):
        if not isinstance(text, str) or not re.sub(r'^#[^\s]+\s*', '', text).strip():
            continue
        groups.setdefault((second // block, text.strip()), []).append([second, second + 1])
    rows = [observation(dict(id=f'S{i}', text=text, source_intervals=intervals))
            for i, ((_, text), intervals) in enumerate(groups.items())]
    return sorted(rows, key=lambda r: r['intervals'][0][0])


def block_of(row, block=BLOCK_SECONDS):
    blocks = {a // block for a, _ in row['intervals']}
    if len(blocks) != 1:
        raise ValueError('Row spans more than one block: ' + row['source_id'])
    return blocks.pop()


def reader_original(query_id, head, question, options):
    from script.controlled_memory_io import START, END
    if len(options) != 5:
        raise ValueError('Five options expected')
    letters = ''.join(f' {chr(65 + i)}: {o} \n' for i, o in enumerate(options))
    return dict(query_id=query_id, head=head, prompts=[
        READER_PREFIX + START + 'placeholder' + END + f' {question} \n Options: \n' + letters + READER_TAIL])


# ---------- categories for training questions (question only, no options) ----------

def category_messages(question, category_id):
    types = '\n'.join(f'{c}. {name}: {req}' for c, (name, req) in qr.CATEGORIES.items())
    name, requirement = qr.CATEGORIES[category_id]
    return dict(head=CATEGORY_PROMPT.format(types=types),
                prompts=[f'Question: {question}\nType: {category_id}. {name}\nAnswer (yes or no):'])


def choose_categories(margins):
    """margins {category_id: log P(yes) - log P(no)}; every type with margin > 0, else the best one."""
    chosen = sorted(c for c, m in margins.items() if m > 0)
    return chosen or [max(margins, key=lambda c: (margins[c], -c))]


# ---------- ablation labels ----------

def ablation_sets(rows):
    """{block: rows without that block}; only blocks that contain rows."""
    blocks = sorted({block_of(r) for r in rows})
    return {b: [r for r in rows if block_of(r) != b] for b in blocks}


def drops(full_logprob, ablated_logprobs):
    """Positive = removing the block lowers the pseudo answer's log-prob (the block helped)."""
    return {b: full_logprob - v for b, v in ablated_logprobs.items()}


# ---------- feature spans ----------

def scoring_windows(question, rewrite, rows):
    return score.windows(qr.scoring_question(question, rewrite), rows)


def target_spans(user_content, request):
    """Character spans of each target observation object inside the serialized request."""
    start = user_content.index('"observations": [')
    end = user_content.index('"context": [', start)
    spans, cursor = {}, start
    for obs in request['observations']:
        text = json.dumps(obs, ensure_ascii=False)
        at = user_content.find(text, cursor, end)
        if at < 0:
            raise ValueError('Target object not found in the scoring prompt: ' + obs['source_id'])
        spans[obs['source_id']] = (at, at + len(text))
        cursor = at + len(text)
    return spans


def token_ranges(offsets, base, spans):
    """Map character spans (relative to user content starting at `base`) to token index lists."""
    out = {}
    for sid, (a, b) in spans.items():
        a, b = a + base, b + base
        ids = [i for i, (s, e) in enumerate(offsets) if e > a and s < b and e > s]
        if not ids:
            raise ValueError('No tokens for ' + sid)
        out[sid] = ids
    return out


# ---------- head ----------

def make_head(torch, width, hidden=256, dropout=0.1):
    nn = torch.nn
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, 1))


def listwise_loss(torch, row_scores, row_blocks, targets, weight=1.0):
    """ListNet over blocks of one question. row_scores [n]; row_blocks [n] block index;
    targets {block: drop}. Block score = mean of its row scores. Targets standardized per question."""
    blocks = sorted(targets)
    index = {b: i for i, b in enumerate(blocks)}
    ids = torch.tensor([index[int(b)] for b in row_blocks], device=row_scores.device)
    sums = torch.zeros(len(blocks), device=row_scores.device).index_add(0, ids, row_scores)
    counts = torch.zeros(len(blocks), device=row_scores.device).index_add(0, ids, torch.ones_like(row_scores))
    predicted = sums / counts
    t = torch.tensor([targets[b] for b in blocks], device=row_scores.device, dtype=row_scores.dtype)
    t = (t - t.mean()) / (t.std() + 1e-3)
    return -weight * (torch.softmax(t, 0) * torch.log_softmax(predicted, 0)).sum()


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else 0.0
