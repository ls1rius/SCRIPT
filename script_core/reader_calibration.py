"""Reader-side calibration on fixed reader inputs (no evidence change).

Question asked: when the evidence is already in the reader's input, does
removing the reader's answer prior, or scoring each option on its own, change
accuracy? Two training-free scorers, both on the archived SCRIPT reader inputs:

  letters   One forward pass over the exact reader input followed by the
            reader's own answer prefix "prediction:"; log-probabilities of the
            five letter tokens, renormalized over the five letters.
  optionwise  Each option alone: the same observations and question, then
            "Proposed answer: <option>", and the yes-vs-no log-odds of the
            first answer token. No other option is shown.

Both are computed with evidence (kept_time) and without (question_only).
Contrastive selection: argmax(score_evidence - a * score_question_only).
The weight a is chosen on Dev-300 only and reported on Rest-200.
Nothing here reads gold labels except `evaluate`, which is called by report.
"""
import math

VERSION = 'reader-calibration-v1'
ANSWER_PREFIX = 'prediction:'
LETTERS = 'ABCDE'
WEIGHTS = tuple(round(0.1 * i, 1) for i in range(16))        # 0.0 .. 1.5, fixed before any result
YES, NO = ('yes', 'Yes'), ('no', 'No')
OPTION_HEAD = ('You are presented with a textual description of a video clip, it consists of frame captions sparsely '
               'sampled from the video. Your task is to judge whether a proposed answer to a question about this video '
               'is correct. Reply with a single word: yes or no.')
OPTION_TAIL = '\n\n###\n\n Is the proposed answer correct for this video? Reply yes or no.'
OPTIONS_MARK = ' Options: \n'


def option_stem(prompt):
    """Prompt text before the options block (examples, observations, question). Must be unique."""
    if prompt.count(OPTIONS_MARK) != 1:
        raise ValueError('Reader prompt must contain exactly one options block')
    return prompt[:prompt.index(OPTIONS_MARK)]


def option_input(final, option):
    """Single-option judging input built from the reader's own prompt; no other option appears."""
    if len(final['prompts']) != 1:
        raise ValueError('Expected one complete reader prompt')
    return dict(head=OPTION_HEAD, prompts=[option_stem(final['prompts'][0]) + ' Proposed answer: ' + option + OPTION_TAIL])


def letter_token_ids(encode):
    """Token ids of the answer prefix and of each letter right after it; fail if not single tokens."""
    prefix = encode(ANSWER_PREFIX)
    ids = []
    for letter in LETTERS:
        full = encode(ANSWER_PREFIX + ' ' + letter)
        if full[:len(prefix)] != prefix or len(full) != len(prefix) + 1:
            raise ValueError('Letter is not one token after the answer prefix: ' + letter)
        ids.append(full[-1])
    return prefix, ids


def word_token_ids(encode, words):
    ids = []
    for word in words:
        token = encode(word)
        if len(token) != 1:
            raise ValueError('Not a single token: ' + word)
        ids.append(token[0])
    return ids


def logsumexp(values):
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def renormalize(values):
    total = logsumexp(values)
    return [v - total for v in values]


def contrast(evidence, prior, weight):
    return [e - weight * q for e, q in zip(evidence, prior)]


def argmax(values):
    return max(range(len(values)), key=lambda i: (values[i], -i))   # ties -> earliest option


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def predictions(scores, method, weight):
    """scores[uid] -> {'letters': {'evidence': [...], 'prior': [...]}, 'optionwise': {...}}."""
    return {uid: argmax(contrast(s[method]['evidence'], s[method]['prior'], weight)) for uid, s in scores.items()}


def select_weight(scores, method, dev, gold):
    """Best weight on Dev only; ties go to the smaller weight (closer to the plain reader)."""
    best = None
    for weight in WEIGHTS:
        pred = predictions({u: scores[u] for u in dev}, method, weight)
        correct = sum(pred[u] == int(gold[u]) for u in dev)
        if best is None or correct > best[1]:
            best = (weight, correct)
    return best


def paired(pred, base, ids, gold):
    fixed = sum(pred[u] == int(gold[u]) and base[u] != int(gold[u]) for u in ids)
    lost = sum(base[u] == int(gold[u]) and pred[u] != int(gold[u]) for u in ids)
    return dict(correct=sum(pred[u] == int(gold[u]) for u in ids), n=len(ids), corrected=fixed, regressed=lost,
                p_exact_mcnemar=exact_mcnemar(fixed, lost), answers_changed=sum(pred[u] != base[u] for u in ids))


def evaluate(scores, gold, dev, rest, archived=None):
    """Plain reader = letters with weight 0. Every method is compared with it on the same ids."""
    ids = dev + rest
    plain = predictions(scores, 'letters', 0.0)
    value = dict(version=VERSION, dev=len(dev), rest=len(rest), weights=list(WEIGHTS), methods={})
    if archived is not None:
        value['plain_vs_archived_reader'] = dict(same=sum(plain[u] == int(archived[u]) for u in ids), compared=len(ids),
            meaning='argmax of letter scores versus the archived greedy constrained answer on the same input')
    for method in ('letters', 'optionwise'):
        weight, dev_correct = select_weight(scores, method, dev, gold)
        chosen = predictions(scores, method, weight)
        no_prior = predictions(scores, method, 0.0)
        value['methods'][method] = dict(
            selected_weight=weight, dev_correct_at_selected=dev_correct,
            rest=dict(selected=paired(chosen, plain, rest, gold), weight0=paired(no_prior, plain, rest, gold)),
            dev=dict(selected=paired(chosen, plain, dev, gold), weight0=paired(no_prior, plain, dev, gold)),
            sweep_all500={str(w): sum(p == int(gold[u]) for u, p in predictions(scores, method, w).items())
                          for w in WEIGHTS},
            sweep_dev={str(w): sum(predictions({u: scores[u] for u in dev}, method, w)[u] == int(gold[u]) for u in dev)
                       for w in WEIGHTS})
    prior_only = {u: argmax(s['letters']['prior']) for u, s in scores.items()}
    errors = [u for u in ids if plain[u] != int(gold[u])]
    value['plain'] = dict(correct=sum(plain[u] == int(gold[u]) for u in ids), n=len(ids),
        errors_matching_question_only=sum(plain[u] == prior_only[u] for u in errors), errors=len(errors))
    return value
