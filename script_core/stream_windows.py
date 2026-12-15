"""Causal segment membership for the local HAVEN-style scene baseline."""
from fractions import Fraction


class SegmentStream:
    def __init__(self):
        self._last = None
        self._segments = {}

    def append(self, pts, source):
        if not isinstance(pts, Fraction) or pts < 0 or (self._last is not None and pts <= self._last):
            raise ValueError("expected strictly increasing rational PTS")
        self._segments.setdefault(pts // 30, []).append((pts, source))
        self._last = pts

    def prefix(self, cut):
        if not isinstance(cut, Fraction) or cut <= 0:
            raise ValueError("invalid exclusive cutoff")
        segments = {}
        for k, items in self._segments.items():
            if 30*k >= cut:
                break
            selected = tuple(src for t, src in items if t < cut)
            if selected:
                segments[k] = selected
        return segments

    def windows(self, cut):
        segments = self.prefix(cut)
        if not segments:
            return
        start = 0
        while True:
            yield {k: segments[k] for k in range(start, start+24) if k in segments}
            if max(segments) < start+24:
                break
            start += 21
