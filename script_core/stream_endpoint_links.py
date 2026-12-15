"""Derive reviewed endpoint differences from an as-of history.

Only literal undo restores a previously accepted version. Re-using an
evidence id in a separate decision never resurrects a withdrawn link.
A difference describes two observations, not the intervening action.
"""
from dataclasses import dataclass

from script_core.stream_revision import Version
from script_core.stream_supplement import SupplementHistory


@dataclass(frozen=True)
class EndpointLink:
    decision: int
    earlier: int
    later: int
    earlier_head: int | None
    later_head: int | None
    status: str


def origins(log):
    """Map each historical version to the original decision restored by undo."""
    result=[]
    for i,v in enumerate(log):
        if v.reason=='undo' and v.fact is not None:
            reverted=log[result[v.previous]]
            origin=result[reverted.previous]
            if (v.fact,v.evidence)!=(log[origin].fact,log[origin].evidence):
                raise ValueError('undo does not restore the exact previous evidence')
            result.append(origin)
        else:
            result.append(i)
    return result


class EndpointHistory(SupplementHistory):
    def links(self,known,*,audit=False):
        _,log=self.snapshot(known)
        resolved=origins(log)
        active={resolved[i]:i for i in self.current(known)}
        rows=[]
        for i,v in enumerate(log):
            if v.reason!='change':
                continue
            a=active.get(resolved[v.previous])
            b=active.get(i)
            if a is not None and b is not None:
                state='supported'
            elif a is None and b is None:
                state='both_unavailable'
            else:
                state='earlier_unavailable' if a is None else 'later_unavailable'
            if audit or state=='supported':
                rows.append(EndpointLink(i,v.previous,i,a,b,state))
        return tuple(rows)

    def undo(self,head,known):
        if type(head) is not int or head not in self.current(known):
            raise ValueError('inactive version')
        if self._log[head].reason!='undo':
            return super().undo(head,known)
        # After reverting a correction, explicitly withdrawing the restored
        # revision must address its current head, never its stale numeric id.
        resolved=origins(self._log)
        target=self._log[resolved[head]]
        if target.reason in ('change','supplement'):
            fact=None
            ev=target.evidence
        elif target.reason in ('instance','misread'):
            prior=self._log[target.previous]
            fact,ev=prior.fact,prior.evidence
        else:
            raise ValueError('original observation is not a revision')
        self._advance(known)
        self._log.append(Version(known,'undo',head,ev,fact))
        return len(self._log)-1
