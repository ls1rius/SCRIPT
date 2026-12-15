"""Review cuts separately from context. Neither axis authorizes an entity merge."""
from dataclasses import dataclass

from script_core.stream_endpoint_links import EndpointHistory, origins


@dataclass(frozen=True)
class Review:
    known: int
    axis: str
    verdict: str
    left: int
    right: int
    evidence: int
    reason: str
    previous: int | None


class ContextHistory(EndpointHistory):
    """One stream. Cuts follow two source images, context follows exact meanings."""
    choices = {'shot': ('edit', 'motion', 'unclear'),
               'context': ('same', 'different', 'unclear')}

    def __init__(self):
        super().__init__()
        self._judgments = []

    def reviews_at(self, known):
        self.snapshot(known)
        return tuple(x for x in self._judgments if x.known <= known)

    def _binding(self, axis, left, right, log):
        version = origins(log)
        if axis == 'shot':
            # Corrections replace interpretations of the same interval.
            # Distinct observations can cite the same file.
            def root(i):
                i = version[i]
                while log[i].reason in ('instance','misread'):
                    i = version[log[i].previous]
                return i
            return axis, root(left), root(right)
        return axis, version[left], version[right]

    def _heads(self, known):
        _, log = self.snapshot(known)
        return {self._binding(r.axis, r.left, r.right, log): i
                for i,r in enumerate(self.reviews_at(known))}

    def judge(self, axis, verdict, left, right, evidence, known, *, reason, previous=None):
        if verdict not in self.choices.get(axis, ()) or not isinstance(reason,str) or not reason.strip():
            raise ValueError('invalid verdict or missing reason')
        sources, log = self.snapshot(known)
        active = self.current(known)
        if not all(type(i) is int and i in active for i in (left,right)):
            raise ValueError('inactive endpoint')
        if type(evidence) is not int or not 0 <= evidence < len(sources):
            raise ValueError('missing replay')
        a,b,x = active[left],active[right],sources[evidence]
        if not x.start <= a.start < a.end <= b.start < b.end <= x.end:
            raise ValueError('replay does not span ordered endpoints')
        if a.source == b.source or x.source in (a.source,b.source):
            raise ValueError('ambiguous provenance')
        key = self._binding(axis,left,right,log)
        if (previous is not None and type(previous) is not int) or self._heads(known).get(key)!=previous:
            raise ValueError('stale review')
        self._advance(known)
        self._judgments.append(Review(known,axis,verdict,left,right,evidence,reason,previous))
        return len(self._judgments)-1

    def relations(self, known, left, right):
        active = self.current(known)
        if not all(type(i) is int and i in active for i in (left,right)):
            raise ValueError('inactive endpoint')
        _,log = self.snapshot(known)
        heads = self._heads(known)
        result = {}
        for axis in self.choices:
            i = heads.get(self._binding(axis,left,right,log))
            if i is not None and self._judgments[i].verdict!='unclear':
                result[axis]=self._judgments[i].verdict
        return result
