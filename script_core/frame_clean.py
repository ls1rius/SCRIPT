"""Clean frame ablation (reader layer only): does a text-selection layer still matter once frames are seen?

Same Qwen2.5-VL-7B reader, same letter scoring (log-probs of A..E after "prediction:"), and the same
16 uniform frames at height 252 with the same frame note as frame-probe-A-v1. Every text input is
scored twice: alone and with the frames placed before it ("+F"). No new selection, scoring or
planning: all text inputs are rebuilt from archived runs and checked against them.

Text inputs (LaViLa captions):
  qonly       question only, no captions
  full        all 180 s captions (full180_time)
  kept        SCRIPT / Q4+ kept rows (kept_time)
  R_*         scheme R on `full`:  uniform 60% budget, 0-9 ranked 60% budget (orig / rq / rqo)
  Rp_*        scheme R+ on `kept`: same four

Pre-registered questions (each answered without and with frames):
  1. Q filtering:   kept vs full
  2. 0-9 ranking:   R_x vs R_uniform and Rp_x vs Rp_uniform (x in orig, rq, rqo)
     cutting 40%:   R_uniform vs full, Rp_uniform vs kept
  plus: frames gain per text input (x+F vs x), and +F inputs vs qonly+F (do captions add to frames).
Criterion for "helps": Rest-200 >= 4 more correct and exact McNemar p < .05; Dev-300 and all 500 reported.
"""
from .reader_calibration import argmax, exact_mcnemar

VERSION = 'frame-clean-ablation-v1'
POOLS = {'R': 'full', 'Rp': 'kept'}
SELECTIONS = ('uniform', 'orig', 'rq', 'rqo')
TEXT_ARMS = ('qonly', 'full', 'kept') + tuple(f'{p}_{s}' for p in POOLS for s in SELECTIONS)
FRAME_SUFFIX = '+F'
ARMS = tuple(a + v for a in TEXT_ARMS for v in ('', FRAME_SUFFIX))


def comparisons():
    """(group, a, b): a is tested against b. Each text comparison is repeated with frames on both sides."""
    out = []
    for v, tag in (('', 'text'), (FRAME_SUFFIX, 'frames')):
        out.append((f'1_q_filter/{tag}', 'kept' + v, 'full' + v))
        for p, pool in POOLS.items():
            out.append((f'2_cut40/{tag}', f'{p}_uniform' + v, pool + v))
            for s in SELECTIONS[1:]:
                out.append((f'2_rank09/{tag}', f'{p}_{s}' + v, f'{p}_uniform' + v))
    for a in TEXT_ARMS:
        out.append(('3_frames_gain', a + FRAME_SUFFIX, a))
    for a in TEXT_ARMS[1:]:
        out.append(('4_captions_over_frames', a + FRAME_SUFFIX, 'qonly' + FRAME_SUFFIX))
    return out


def paired(pred_a, pred_b, ids, gold):
    fixed = sum(pred_a[u] == int(gold[u]) and pred_b[u] != int(gold[u]) for u in ids)
    lost = sum(pred_b[u] == int(gold[u]) and pred_a[u] != int(gold[u]) for u in ids)
    return dict(a_correct=sum(pred_a[u] == int(gold[u]) for u in ids),
                b_correct=sum(pred_b[u] == int(gold[u]) for u in ids), n=len(ids),
                corrected=fixed, regressed=lost, p_exact_mcnemar=exact_mcnemar(fixed, lost))


def helps(rest):
    return rest['a_correct'] - rest['b_correct'] >= 4 and rest['p_exact_mcnemar'] < 0.05


def evaluate(scores, gold, dev, rest):
    """scores: {uid: {arm: normalized letter log-probs}}."""
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest)
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in ARMS}
    value = dict(version=VERSION, correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in us)
                                              for g, us in groups.items()} for a in ARMS},
                 comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    return value
