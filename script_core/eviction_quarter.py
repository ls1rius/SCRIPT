"""One committed record per complete quartet of evictions."""

import struct
import numpy as np

PENDING = struct.Struct("<Bf100s")
COUNT = struct.Struct("<I")
POLICIES = ("P1", "F", "P3", "P4", "A", "I")


def contrasts(x, prototypes):
    """Rows are preceding live, departing and following live int8 keys."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (3, 768) or prototypes.shape != (33, 768):
        raise ValueError("key dimensions")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(norm > 0):
        raise ValueError("zero keys")
    x = x / norm
    labels = (x @ prototypes.T).argmax(axis=1)
    action = int(labels[0] != labels[1]) + int(labels[2] != labels[1])
    novelty = np.float32(1) - max(x[0] @ x[1], x[2] @ x[1])
    return action, float(novelty), int(labels[1])


def update(store, policy, code, action, novelty):
    if (
        len(store) < PENDING.size + COUNT.size
        or policy not in POLICIES
        or len(code) != 100
    ):
        raise ValueError("policy or code")
    phase, best, record = PENDING.unpack_from(store)
    count = COUNT.unpack_from(store, PENDING.size)[0]
    if len(store) != PENDING.size + COUNT.size + count * 100 or phase > 3:
        raise ValueError("store format")
    score = (
        (1.0 if phase == POLICIES.index(policy) else 0.0)
        if policy in POLICIES[:4]
        else (action if policy == "A" else novelty)
    )
    if phase == 0 or score > best:
        best, record = score, code
    if phase == 3:
        store.extend(record)
        PENDING.pack_into(store, 0, 0, 0.0, b"")
        COUNT.pack_into(store, PENDING.size, count + 1)
    else:
        PENDING.pack_into(store, 0, phase + 1, best, record)
