"""Keep obsolete wording outside the evidence payload when locating an image."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Pointer:
    ms: int
    jpeg: str
    version: int
    verify_retired: bool


@dataclass(frozen=True)
class Candidate:
    ms: int
    jpeg: str
    version: int
    old: float
    current: float
    revised: bool


def route(candidates,*,protected=0,budget=16):
    if not 0<=protected<=budget or not budget:
        raise ValueError('bad budget')
    sources={}
    for c in candidates:
        if not c.jpeg or sources.setdefault(c.ms,c.jpeg)!=c.jpeg:
            raise ValueError('ambiguous image address')
        if not math.isfinite(c.old) or not math.isfinite(c.current):
            raise ValueError('bad score')
        if not c.revised and c.old!=c.current:
            raise ValueError('different scores without revision')
    if len(sources)<budget:
        raise ValueError('insufficient distinct frames')
    chosen={}
    for priority,limit in [(lambda c:c.old,protected),(lambda c:max(c.old,c.current),budget)]:
        if len(chosen)>=limit:continue
        for c in sorted(candidates,key=lambda c:(-priority(c),c.ms)):
            if c.ms in chosen:continue
            retired=c.revised and (limit==protected or c.old>c.current)
            chosen[c.ms]=Pointer(c.ms,c.jpeg,c.version,bool(retired))
            if len(chosen)==limit:break
    return list(chosen.values())
