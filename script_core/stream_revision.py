"""Append-only interpretations of source-bound observations from one video.

All times are integer milliseconds on the stream clock. Caller supplies
question-blind observations, including those extracted during replay. A
decision references their IDs only. This layer cannot verify semantic truth.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Observation:
    source: str
    scene: str
    event: str
    entity: str
    description: str
    start: int
    end: int
    known: int

    def __post_init__(self):
        if not all(type(v) is int for v in (self.start, self.end, self.known)):
            raise ValueError("integer clock required")
        if not 0 <= self.start < self.end <= self.known:
            raise ValueError("evidence beyond stream frontier")
        for v in (self.source, self.scene, self.event, self.entity, self.description):
            if not isinstance(v, str) or not v.strip():
                raise ValueError("missing provenance or content")


@dataclass(frozen=True)
class Version:
    known: int
    reason: str
    previous: int | None
    evidence: int
    fact: Observation | None


class History:
    def __init__(self):
        self._sources = []
        self._log = []
        self._frontier = 0

    def _advance(self, t):
        if type(t) is not int or t < self._frontier:
            raise ValueError("non-monotone knowledge clock")
        self._frontier = t

    def observe(self, observation, *, replay=False):
        if not isinstance(observation, Observation):
            raise TypeError("expected observation")
        self._advance(observation.known)
        idx = len(self._sources)
        self._sources.append(observation)
        if not replay:
            self._log.append(Version(observation.known, 'observe', None, idx, observation))
        return idx

    def snapshot(self, known):
        if type(known) is not int or known < 0:
            raise ValueError("invalid snapshot")
        return (tuple(o for o in self._sources if o.known <= known),
                tuple(v for v in self._log if v.known <= known))

    def current(self, known, *, at=None, entity=None):
        if at is not None and (type(at) is not int or not 0 <= at <= known):
            raise ValueError("invalid event time")
        _, log = self.snapshot(known)
        heads = {}
        for i, version in enumerate(log):
            if version.reason == 'unresolved':
                continue
            if version.previous is not None and version.reason != 'change':
                del heads[version.previous]
            if version.fact is not None:
                heads[i] = version.fact
        return {i: o for i, o in heads.items()
                if (at is None or o.start <= at < o.end)
                and (entity is None or entity == o.entity)}

    def decide(self, head, evidence, reason, known):
        active = self.current(known)
        old = active[head]
        if type(evidence) is not int or not 0 <= evidence < len(self._sources):
            raise ValueError("unknown evidence")
        new = self._sources[evidence]
        if new.known > known or new in active.values():
            raise ValueError("need an available, uncommitted observation")
        if reason == 'unresolved':
            fact = None
        elif reason == 'change':
            if old.entity != new.entity or old.end > new.start or old.description == new.description:
                raise ValueError("need distinct ordered states of one entity")
            fact = new
        elif reason in ('instance', 'misread'):
            if (old.start, old.end, old.event, old.scene) != (new.start, new.end, new.event, new.scene):
                raise ValueError("correction must cover the same observation")
            identity_changed = old.entity != new.entity
            content_changed = old.description != new.description
            if (identity_changed, content_changed) != (reason == 'instance', reason == 'misread'):
                raise ValueError("correction exceeds scope")
            fact = new
        else:
            raise ValueError("unknown reason")
        self._advance(known)
        self._log.append(Version(known, reason, head, evidence, fact))
        return len(self._log) - 1

    def undo(self, head, known):
        if head not in self.current(known):
            raise ValueError("inactive version")
        version = self._log[head]
        if version.reason not in ('misread', 'instance', 'change'):
            raise ValueError("expected active revision")
        prior = self._log[version.previous]
        restored = None if version.reason == 'change' else prior.fact
        self._advance(known)
        self._log.append(Version(known, 'undo', head, prior.evidence, restored))
        return len(self._log) - 1
