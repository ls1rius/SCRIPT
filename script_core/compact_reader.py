"""Serve compact memories with a lazy timestamp shortcut and fixed batch shape."""

import numpy as np

from script_core.clock_route import retrieve
from script_core.long_memory import COUNT
from script_core.packed_stream import PackedStream
from script_core.packet_key8 import ROOM, Key8
from script_core.pooled_key8 import PooledKey8
from script_core.reserved_index import fit
from script_core.sealed_index import HEADER, decode


def finish_four(state, encode):
    """Commit only real outputs. Return the number of encoder inputs, including padding."""

    def padded(images):
        n = len(images)
        features = encode(images + [images[-1]] * (4 - n))
        if len(features) != 4:
            raise ValueError("encoder must return four vectors")
        return features[:n]

    return 4 if state.flush(padded) else 0


def read_compact(state, stem, score, *, encode=None):
    """Return 16 chronological (time, image) pairs and query-side image encode count.

    score receives a question stem and 192 rows, and must L2-normalize each row
    before matching. encode receives four PIL images. Both are lazy. Time-only
    reads leave pending slots untouched and display the same transcoded pixels.
    """
    if not isinstance(state, (Key8, PackedStream, PooledKey8)) or state.n < COUNT:
        raise ValueError("expected filled compact memory")
    packed = isinstance(state, (PackedStream, PooledKey8))
    times = (
        [HEADER.unpack_from(v)[0] / 1000 for v in state.entries.values()]
        if packed
        else state.times()
    )
    cost = 0

    def similarities():
        nonlocal cost
        if packed and state.pending:
            if encode is None:
                raise ValueError("missing image encoder for deferred slots")
            cost = finish_four(state, encode)
        sims = np.asarray(score(stem, state.matrix()))
        if sims.shape != (COUNT,) or not np.isfinite(sims).all():
            raise ValueError("invalid similarities")
        return sims.tolist()

    chosen = retrieve(stem, times, similarities)
    positions = {t: i for i, t in enumerate(times)}
    if not packed:
        return [(t, state.image(positions[t])) for t in chosen], cost
    entries = list(state.entries.items())
    pending = set(state.pending)
    output = []
    for t in chosen:
        site, data = entries[positions[t]]
        if site in pending:
            data = fit(data[: 8 + HEADER.unpack_from(data)[1]], ROOM)
        output.append((t, decode(data[8 : 8 + HEADER.unpack_from(data)[1]])))
    return output, cost
