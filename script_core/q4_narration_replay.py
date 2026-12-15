"""Reader-only replay with human Ego4D narrations in place of machine captions.

Question answered: with the same reader and the same presentation, how far does
accuracy move when the observations are human-written narrations of the clip
instead of LaViLa captions? Narration text is never rewritten. Gold labels are
not an input to any arm.
"""
import csv
import json
import math
import re

from . import q_evidence as q
from .q4_reader_replay import exact_mcnemar

VERSION = 'Q4-narration-replay-v1'
COPIED = ('kept_time', 'full180_time', 'question_only')   # byte-identical inputs of the parent replay
PASSES = {'human_pass1': ('narration_pass_1',), 'human_pass2': ('narration_pass_2',),
          'human_both': ('narration_pass_1', 'narration_pass_2')}
ARMS = {
    'kept_time': 'LaViLa captions kept by SCRIPT, chronological (parent replay input, reproduction control)',
    'full180_time': 'All LaViLa captions of the clip, chronological (parent replay input, reproduction control)',
    'question_only': 'No observations (parent replay input, reproduction control)',
    'human_pass1': 'Human Ego4D narrations of the clip, first annotator only',
    'human_pass2': 'Human Ego4D narrations of the clip, second annotator only',
    'human_both': 'Human Ego4D narrations of the clip, both annotators interleaved by time',
}
BASELINES = ('full180_time', 'kept_time')
COLUMNS = ['video_uid', 'video_dur', 'narration_source', 'narration_ind', 'narration_time',
           'clip_start', 'clip_end', 'clip_text', 'tag_verb', 'tag_noun']


def load_narrations(path, wanted):
    """{video_uid: [(time, pass, index, text)]} for the wanted source videos of EgoClip."""
    csv.field_size_limit(10 ** 9)
    found = {}
    with open(path, newline='') as stream:
        reader = csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE)
        if next(reader)[:len(COLUMNS)] != COLUMNS:
            raise ValueError('Unexpected EgoClip columns')
        for row in reader:
            if row[0] in wanted:
                found.setdefault(row[0], []).append((float(row[4]), row[2], int(row[3]), row[7]))
    return found


def load_official_narrations(path, wanted):
    """Read the official Ego4D export, retaining timestamps and annotator passes."""
    with path.open() as stream:
        videos = json.load(stream)
    found = {}
    for video in wanted & videos.keys():
        record = videos[video]
        rows = []
        for source in PASSES['human_both']:
            for index, item in enumerate((record.get(source) or {}).get('narrations') or []):
                timestamp, text = item.get('timestamp_sec'), item.get('narration_text')
                if not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
                    raise ValueError(f'Invalid Ego4D timestamp for {video}/{source}/{index}')
                if isinstance(text, str):
                    rows.append((timestamp, source, index, text))
        found[video] = rows
    return found


def load_recap(paths, wanted):
    """{video_uid: {(start, end, text)}} from VideoRecap clip-caption pickles (Ego4D narrations).

    The pickles are third-party data: only numpy scalars may be reconstructed.
    Annotator identity is not recorded there, and exact repeats are dropped.
    """
    import pickle
    import numpy

    class Safe(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in {('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar')}:
                return numpy.core.multiarray.scalar
            if (module, name) == ('numpy', 'dtype'):
                return numpy.dtype
            raise pickle.UnpicklingError(f'Blocked pickle global {module}.{name}')
    found = {}
    for path in paths:
        with open(path, 'rb') as stream:
            for video, begin, end, text in Safe(stream).load():
                if video in wanted:
                    found.setdefault(video, set()).add((float(begin), float(end), text))
    return found


def recap_rows(records, begin, end):
    """Reader rows for VideoRecap narrations whose clip midpoint lies in [begin, end)."""
    rows, skipped = [], 0
    for first, last, text in sorted(records):
        middle = (first + last) / 2
        if not begin <= middle < end:
            continue
        if not re.sub(r'^#[^\s]+\s*', '', text).strip():
            skipped += 1
            continue
        second = int(math.floor(middle - begin))
        rows.append(q.observation(dict(id=f'H_{len(rows)}', text=text, source_intervals=[[second, second + 1]])))
    rows.sort(key=lambda row: row['intervals'][0][0])
    return rows, skipped


def narration_rows(records, begin, end, passes):
    """Reader rows for narrations stamped inside [begin, end) of the source video.

    A narration has one timestamp, not a duration; it is shown in the 1-second
    cell that contains it, the same grid the 1-FPS captions use. Narrations that
    are only a tag (e.g. '#unsure') carry no observation and are skipped.
    """
    rows, skipped = [], 0
    for time, source, index, text in sorted(records):
        if not begin <= time < end or source not in passes:
            continue
        if not re.sub(r'^#[^\s]+\s*', '', text).strip():
            skipped += 1
            continue
        second = int(math.floor(time - begin))
        rows.append(q.observation(dict(id=f'H{source[-1]}_{index}', text=text, source_intervals=[[second, second + 1]])))
    if len({row['source_id'] for row in rows}) != len(rows):
        raise ValueError('Repeated narration identity')
    return rows, skipped


def words(text):
    return set(re.findall(r'[a-z]+', text.lower())) - {'c', 'the', 'a', 'an', 'with', 'in', 'on', 'of', 'to', 'and'}


def overlap(human, machine):
    """Mean Jaccard word overlap between each narration and the caption of its second."""
    by_second = {begin: words(row['text']) for row in machine for begin, _ in row['intervals']}
    scores = []
    for row in human:
        other, mine = by_second.get(row['intervals'][0][0]), words(row['text'])
        if other and mine:
            scores.append(len(mine & other) / len(mine | other))
    return sum(scores) / len(scores) if scores else None


def summarize(results, ids, gold, reference, rows_meta, arms=None):
    """results[uid][arm] -> answer record. Missing questions are pending, not wrong."""
    arms = arms or ARMS
    human = [a for a in arms if a.startswith('human_')]
    done = [u for u in ids if u in results and set(results[u]) >= set(arms)]
    n = len(done)
    report = dict(planned=len(ids), completed=n, complete=n == len(ids), arms={})
    correct = {a: {u: str(results[u][a]['selected_option']) == str(gold[u]) for u in done} for a in arms}
    for arm in arms:
        row = dict(meaning=arms[arm], correct=sum(correct[arm].values()),
                   accuracy=sum(correct[arm].values()) / n if n else None)
        for key in ('rows', 'input_tokens'):
            row['mean_' + key] = sum(rows_meta[u][arm][key] for u in done) / n if n else None
        row['mean_answer_seconds'] = sum(results[u][arm]['seconds'] for u in done) / n if n else None
        for base in BASELINES:
            fixed = sum(correct[arm][u] and not correct[base][u] for u in done)
            lost = sum(correct[base][u] and not correct[arm][u] for u in done)
            row['vs_' + base] = dict(corrected=fixed, regressed=lost, p_exact_mcnemar=exact_mcnemar(fixed, lost),
                answers_changed=sum(results[u][arm]['selected_option'] != results[u][base]['selected_option'] for u in done))
        report['arms'][arm] = row
    report['control_reproduction'] = {arm: dict(
        same_as_parent_replay=sum(str(results[u][arm]['selected_option']) == str(reference[u][arm]) for u in done),
        compared=n) for arm in COPIED}
    # Questions the reader misses with machine captions no matter which of the two sets it reads.
    stuck = [u for u in done if not correct['kept_time'][u] and not correct['full180_time'][u]]
    solid = [u for u in done if correct['kept_time'][u] and correct['full180_time'][u]]
    report['machine_caption_wrong_both'] = dict(count=len(stuck), now_correct={
        a: sum(correct[a][u] for u in stuck) for a in human})
    report['machine_caption_right_both'] = dict(count=len(solid), still_correct={
        a: sum(correct[a][u] for u in solid) for a in human})
    return report
