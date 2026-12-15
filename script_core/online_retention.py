"""Causal frame retention. Policies see neither the query nor its time.

Indices identify retained payloads in a replay. A new prefix may only keep
old slots or insert the new observation. No access to evicted payloads.
"""

import heapq
import random


def spread(n, capacity):
    """Even grid, plus remaining half-step sites in bit-reversed order.

    A grid doubling only promotes sites that were already on the previous
    grid. Within a grid level the number of extra slots never increases.
    """
    if n < 0 or capacity < 1:
        raise ValueError("invalid prefix or capacity")
    if n <= capacity:
        return list(range(n))
    step = 1 << ((n - 1) // capacity).bit_length()
    base = list(range(0, n, step))
    extra = range(step // 2, n, step)
    width = capacity.bit_length()
    order = sorted(range(len(extra)), key=lambda i: format(i, f"0{width}b")[::-1])
    return sorted(base + [extra[i] for i in order[: capacity - len(base)]])


def reservoir(n, capacity, seed):
    """Algorithm R, replayed from the start with a fixed, content-blind seed."""
    rng = random.Random(seed)
    slots = list(range(min(n, capacity)))
    for i in range(capacity, n):
        j = rng.randrange(i + 1)
        if j < capacity:
            slots[j] = i
    return sorted(slots)


class ChangePairs:
    """Keep the largest local changes in non-overlapping consecutive pairs.

    Index-only replay. A pending frame uses a slot, temporarily evicting
    the first frame of the weakest pair when full. The last pair is therefore always present.
    """

    def __init__(self, capacity):
        if capacity < 2 or capacity % 2:
            raise ValueError("even capacity >=2 required")
        self.limit = capacity // 2
        self.pairs = []
        self.n = 0
        self.pending = None
        self.spare = None

    def push(self, thumbnail):
        import numpy as np

        if self.pending is None:
            if len(self.pairs) == self.limit:
                self.spare = heapq.heappop(self.pairs)[1]
            self.pending = thumbnail.astype(np.float32)
        else:
            delta = np.abs(thumbnail - self.pending).mean(axis=-1)
            # 8x8 grid. Subtract the median change to downweight global motion.
            blocks = delta.reshape(8, delta.shape[0] // 8, 8, delta.shape[1] // 8).mean(
                axis=(1, 3)
            )
            score = float(
                np.partition(blocks.ravel(), -4)[-4:].mean() - np.median(blocks)
            )
            heapq.heappush(self.pairs, (score, self.n))
            self.pending = None
            self.spare = None
        self.n += 1

    def indices(self):
        result = [j for _, end in self.pairs for j in (end - 1, end)]
        if self.pending is not None:
            result.append(self.n - 1)
            if self.spare is not None:
                result.append(self.spare)
        return sorted(result)


def hit(times, spans):
    return all(any(a <= t < b for t in times) for a, b in spans)


def interventions(times, spans, baseline, seed):
    """Offline diagnostic: insert one mid-interval observation per uncovered span.
    Control inserts the same number of random unseen frames into the same slots.
    """
    rng = random.Random(seed)
    kept = set(baseline)
    protected = set()
    for a, b in sorted(spans, key=lambda s: s[1] - s[0]):
        candidates = [i for i, t in enumerate(times) if a <= t < b]
        if not candidates:
            continue
        chosen = min(
            candidates,
            key=lambda i: (
                i not in protected,
                i not in kept,
                abs(times[i] - (a + b) / 2),
            ),
        )
        protected.add(chosen)
    extra = protected - kept
    if len(protected) > len(kept):
        raise ValueError("too many targets")
    shared = kept - set(rng.sample(sorted(kept - protected), len(extra)))
    control = rng.sample(sorted(set(range(len(times))) - kept), len(extra))
    return sorted(shared | extra), sorted(shared | set(control))


class IntervalWinners:
    """One payload per time bucket. Buckets only merge, never split.

    Use a current frame when it beats its bucket's representative. At a
    merge, compare only the two stored representatives. One extra tiny
    thumbnail suffices for a caller to score an incoming frame.
    """

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.slots = {}
        self.n = 0

    def push(self, score):
        grid = spread(self.n + 1, self.capacity)
        for removed in self.slots.keys() - set(grid):
            left = max(start for start in grid if start < removed)
            self.slots[left] = max(self.slots[left], self.slots.pop(removed))
        candidate = (score, -self.n)
        key = grid[-1]
        self.slots[key] = max(candidate, self.slots.get(key, candidate))
        self.n += 1

    def indices(self):
        return sorted(-neg for _, neg in self.slots.values())


class OnlineFrameBank:
    """Bounded RGB store. Each push consumes a single current observation.

    The payload buffer is allocated once. With no score, the oldest frame
    wins every bucket. Scores are optional and supplied at observation time.
    """

    def __init__(self, capacity, shape=(196, 336, 3)):
        import numpy as np

        self.policy = IntervalWinners(capacity)
        self.frames = np.empty((capacity, *shape), dtype=np.uint8)
        self.timestamps = np.empty(capacity, dtype=np.float64)
        self._position = {}
        self._last_time = None

    def push(self, timestamp, frame, score=0.0):
        import math

        if not math.isfinite(timestamp) or not math.isfinite(score):
            raise ValueError("invalid timestamp or score")
        if self._last_time is not None and timestamp <= self._last_time:
            raise ValueError("non-increasing timestamp")
        if frame.shape != self.frames.shape[1:] or frame.dtype != self.frames.dtype:
            raise ValueError("frame format mismatch")
        now = self.policy.n
        self.policy.push(score)
        active = set(self.policy.indices())
        self._last_time = timestamp
        if now not in active:
            return
        removed = self._position.keys() - active
        slot = self._position.pop(removed.pop()) if removed else len(self._position)
        self.frames[slot] = frame
        self.timestamps[slot] = timestamp
        self._position[now] = slot

    def observations(self):
        """Yield chronological read-only views, valid until the next push."""
        for index in sorted(self._position):
            slot = self._position[index]
            view = self.frames[slot].view()
            view.flags.writeable = False
            yield index, float(self.timestamps[slot]), view
