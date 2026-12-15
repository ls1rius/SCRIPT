"""Publish or withdraw a late observation without revising adjacent facts."""
from script_core.stream_revision import History,Version


class SupplementHistory(History):
    def __init__(self):
        super().__init__()
        self._reviews={}

    def publish(self,evidence,known,*,review,source):
        if type(evidence) is not int or not 0<=evidence<len(self._sources):
            raise ValueError('unknown observation')
        fact=self._sources[evidence]
        if fact.source!=source or type(review) is not str or not review.strip():
            raise ValueError('missing or mismatched source review')
        if fact.known>known or fact.end>=fact.known:
            raise ValueError('not an available retrospective observation')
        if any(i!=evidence and o.source==source for i,o in enumerate(self._sources)):
            raise ValueError('ambiguous source')
        if any(v.evidence==evidence for v in self._log):
            raise ValueError('source already used')
        if review in self._reviews.values():
            raise ValueError('review already used')
        self._advance(known)
        i=len(self._log)
        self._log.append(Version(known,'supplement',None,evidence,fact))
        self._reviews[i]=review
        return i

    def reviews(self,known):
        _,log=self.snapshot(known)
        return {k:v for k,v in self._reviews.items() if k<len(log)}

    def undo(self,head,known):
        if head not in self.current(known) or self._log[head].reason!='supplement':
            return super().undo(head,known)
        v=self._log[head]
        self._advance(known)
        self._log.append(Version(known,'undo',head,v.evidence,None))
        return len(self._log)-1
