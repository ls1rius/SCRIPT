"""Frame choice, part 2: SCRIPT-chosen seconds + similarity, and uniform 16 plus 8 extra frames.

Same reader, letter scoring, frame size, frame note and question-only EVA-CLIP-8B similarity as
frame-sim-videotree-question-v1 (similarities and VideoTree seconds are reused from that run).

Selections (frames always shown in time order):
  uniform16            uniform 16 (5, 16, ..., 174), rescored as the baseline
  script_sim16         16 most similar among the seconds of SCRIPT/Q4+ kept rows
  script_direct_sim16  16 most similar among the seconds of rows SCRIPT labeled direct
                       (fewer than 16 -> fill by similarity from the other seconds; none -> sim16)
  uniform24            uniform 24 (control for showing more frames)
  u16_sim8             uniform 16 + the 8 most similar of the other seconds (whole clip)
  u16_vt_sim8          uniform 16 + the 8 most similar of the other VideoTree-selected seconds
  u16_script_sim8      uniform 16 + the 8 most similar of the other SCRIPT-kept seconds
Any pool short of the needed count is filled by similarity from the remaining seconds (counted).

Pre-registered: (A) script_sim16 and script_direct_sim16 vs uniform16; (B) u16_*_sim8 vs uniform24
(does "similar" beat "evenly" for the same 24 frames), plus u16_*_sim8 and uniform24 vs uniform16.
Each with qonly and full captions; helps = Rest-200 >= 4 more correct and exact McNemar p < .05.
"""
from .frame_probe import frame_times
from .frame_sim import top_by_similarity, spread
from .frame_clean import paired, helps
from .reader_calibration import argmax

VERSION = 'frame-sim-plus-script-and-uniform-extra-v1'
SECONDS = 180
SELECTIONS = ('uniform16', 'script_sim16', 'script_direct_sim16', 'uniform24',
              'u16_sim8', 'u16_vt_sim8', 'u16_script_sim8')
COUNTS = dict(uniform16=16, script_sim16=16, script_direct_sim16=16, uniform24=24,
              u16_sim8=24, u16_vt_sim8=24, u16_script_sim8=24)
TEXTS = ('qonly', 'full')
ARMS = tuple(f'{t}+{s}' for t in TEXTS for s in SELECTIONS)


def pool_seconds(rows, seconds=SECONDS):
    out = set()
    for row in rows:
        for a, b in row['intervals']:
            out.update(t for t in range(int(a), max(int(a) + 1, int(-(-b // 1)))) if 0 <= t < seconds)
    return sorted(out)


def fill(similarity, chosen, pool, count, seconds=SECONDS):
    """Top-similar from pool (excluding chosen) up to count; shortfall from the rest. -> (list, short?)"""
    taken = set(chosen)
    extra = top_by_similarity(similarity, [t for t in pool if t not in taken], count - len(chosen))
    short = len(extra) < count - len(chosen)
    if short:
        rest = [t for t in range(seconds) if t not in taken | set(extra)]
        extra += top_by_similarity(similarity, rest, count - len(chosen) - len(extra))
    return sorted(list(chosen) + extra), short


def select(similarity, vt_seconds, kept_seconds, direct_seconds, seconds=SECONDS):
    if len(similarity) != seconds:
        raise ValueError('similarity must cover every second')
    u16 = frame_times(16, seconds)
    out, short = dict(uniform16=u16, uniform24=frame_times(24, seconds)), {}
    out['script_sim16'], short['script_sim16'] = fill(similarity, [], kept_seconds, 16)
    out['script_direct_sim16'], short['script_direct_sim16'] = fill(similarity, [], direct_seconds, 16)
    out['u16_sim8'], short['u16_sim8'] = fill(similarity, u16, range(seconds), 24)
    out['u16_vt_sim8'], short['u16_vt_sim8'] = fill(similarity, u16, vt_seconds or [], 24)
    out['u16_script_sim8'], short['u16_script_sim8'] = fill(similarity, u16, kept_seconds, 24)
    for name, times in out.items():
        if len(set(times)) != COUNTS[name] or len(times) != COUNTS[name]:
            raise ValueError(f'{name} does not have {COUNTS[name]} distinct seconds')
    flags = dict(short=short, no_direct=not direct_seconds, no_videotree=not vt_seconds,
                 kept_seconds=len(kept_seconds), direct_seconds=len(direct_seconds))
    return out, flags


def comparisons():
    out = []
    for t in TEXTS:
        for s in ('script_sim16', 'script_direct_sim16'):
            out.append(('A_script_pool_vs_uniform', f'{t}+{s}', f'{t}+uniform16'))
        for s in ('u16_sim8', 'u16_vt_sim8', 'u16_script_sim8'):
            out.append(('B_similar_vs_even_extra', f'{t}+{s}', f'{t}+uniform24'))
        for s in ('uniform24', 'u16_sim8', 'u16_vt_sim8', 'u16_script_sim8'):
            out.append(('B_extra_vs_uniform16', f'{t}+{s}', f'{t}+uniform16'))
    for s in SELECTIONS:
        out.append(('C_captions_with_frames', f'full+{s}', f'qonly+{s}'))
    return out


def evaluate(scores, gold, dev, rest):
    ids = dev + rest
    groups = dict(all=ids, dev=dev, rest=rest)
    pred = {a: {u: argmax(scores[u][a]) for u in ids} for a in ARMS}
    value = dict(version=VERSION, correct={a: {g: sum(pred[a][u] == int(gold[u]) for u in us)
                                              for g, us in groups.items()} for a in ARMS}, comparisons=[])
    for group, a, b in comparisons():
        r = {g: paired(pred[a], pred[b], us, gold) for g, us in groups.items()}
        value['comparisons'].append(dict(group=group, a=a, b=b, helps_on_rest=helps(r['rest']), **r))
    return value
