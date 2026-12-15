"""Question-blind source graph, with a read-only search projection."""
from collections import defaultdict
from dataclasses import asdict
import re

import numpy as np

from script_core.stream_revision import History, Observation


def parse(raw, generated):
    """Parsed fields are index hints only. Preserve the source even on failure."""
    lines = [line.strip() for line in generated.splitlines() if line.strip()]
    header = bool(lines and '|' not in lines[0] and len(lines[0]) > 2)
    label = lines[0] if header else re.split(r'(?<=[.!?])\s+', raw)[0]
    events, skipped = [], []
    for line in lines[int(header):]:
        fields = [s.strip() or '-' for s in line.split('|')]
        if len(fields) != 4 or not any(x != '-' for x in fields):
            skipped.append(line)
            continue
        events.append(fields)
    return dict(label=label, label_source='generated' if header else 'first_sentence',
                fields=events, skipped=skipped)


def event_text(fields):
    return ' '.join(s for s in fields if s != '-')


def build_memory(key, segments, parsed, settings, tape, tape_sha):
    """Construct chronological prefix scenes and candidate links, never merge instances."""
    if len(segments) != len(parsed) or len(settings) != len(segments):
        raise ValueError('unaligned observations')
    evidence = dict(tape=str(tape), sha=tape_sha, frames={})
    scenes, observations, entities, events, states = [], [], {}, {}, {}
    history = History()
    mentions = defaultdict(list)
    for i, (seg, record, vec) in enumerate(zip(segments, parsed, settings)):
        assert seg['index'] == i
        start = 30000*i
        frames = seg['frames']
        assert frames and all(start <= r['ms'] < start+30000 for r in frames)
        evidence['frames'][str(i)] = frames
        # Logical segment clock. A final short segment closes at EOF.
        known = 30000*(seg['available_after_segment']+1)
        sim = float(vec @ settings[i-1]) if i else None
        if i == 0 or sim < .75:
            scenes.append(dict(start=i, title=record['label'], members=[]))
        sid = len(scenes)-1
        scene = scenes[sid]
        scene['members'].append(i)
        scene['end_exclusive'] = i+1
        obs = dict(index=i, source=f'{key}#{i}', raw=seg['raw'], scene=sid,
                   known=known, previous_similarity=sim, label=record['label'],
                   label_source=record['label_source'], skipped=record['skipped'],
                   events=[], channels={'vision':seg['raw'], 'asr':None, 'ocr':None})
        observations.append(obs)
        for j, fields in enumerate(record['fields']):
            eid = f'{i}.{j}'
            participants = {}
            for role, name in [('subject', fields[0]), ('other', fields[2])]:
                norm = ' '.join(name.casefold().split())
                if norm in ('', '-', 'unknown', 'none', 'n/a') or norm.startswith('-'):
                    continue
                mid = f'{eid}.{role}'
                # The other field may be a location or free text. Keep its role tentative.
                prev = next((x for x in reversed(mentions[norm]) if entities[x]['segment'] < i), None)
                entities[mid] = dict(mention=name, segment=i, role=role, scene=sid,
                                     identity=None, candidate=prev, event=eid)
                mentions[norm].append(mid)
                participants[role] = mid
            obs['events'].append(eid)
            events[eid] = dict(segment=i, relation=fields[1], participants=participants,
                               fields=fields, source=obs['source'], verified=False)
            if fields[3] not in ('-', 'unknown', 'N/A'):
                states[eid] = dict(description=fields[3], binding='unverified', event=eid,
                                   source=obs['source'], known=known, scope='sample_set')
            # Interval is the provenance envelope of an interpretation, not state duration.
            fact = Observation(obs['source'], str(sid), eid,
                               participants.get('subject', 'unbound:'+eid),
                               event_text(fields), start, start+30000, known)
            history.observe(fact)
    log = history.snapshot(observations[-1]['known'])[1]
    return dict(video=key, evidence=evidence, observations=observations, scenes=scenes,
                entities=entities, events=events, states=states, versions=[asdict(v) for v in log])


def restore_history(memory):
    """Read-only pilot log contains initial observations. Fork before applying a revision."""
    h = History()
    for v in memory['versions']:
        if v['reason'] != 'observe':
            raise ValueError('expected an initial snapshot')
        h.observe(Observation(**v['fact']))
    return h


def projection(memory, embedding):
    """Scene vectors contain only observations through the segment being indexed."""
    raw, event, scene, owners = [], [], [], []
    for obs in memory['observations']:
        i = obs['index']
        raw.append(embedding[obs['raw']])
        if memory['scenes'][obs['scene']]['start'] == i:
            total = np.zeros_like(raw[-1])
        total += embedding[obs['label']]
        scene.append(total / max(np.linalg.norm(total), 1e-8))
        for eid in obs['events']:
            event.append(embedding[event_text(memory['events'][eid]['fields'])])
            owners.append(i)
        if not obs['events']:
            event.append(raw[-1])
            owners.append(i)
    return tuple(map(np.array, (raw, event, scene, owners)))


def rank(index, question):
    raw, event, scene, owners = index
    event_scores = event @ question
    peaks = np.full(len(raw), -np.inf)
    np.maximum.at(peaks, owners, event_scores)
    parts = np.column_stack((raw @ question, peaks, scene @ question))
    z = (parts - parts.mean(0)) / parts.std(0).clip(1e-8)
    score = z.mean(1)
    assert np.isfinite(score).all()
    order = np.argsort(-score, kind='stable').tolist()
    return dict(components=parts.tolist(), event_scores=event_scores.tolist(),
                score=score.tolist(), rank=order, selected=sorted(order[:8]))
