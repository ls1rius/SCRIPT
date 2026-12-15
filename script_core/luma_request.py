"""Choose at most one surviving picture for a single historical request."""

from script_core.twin_luma_small import Y, CAP, slot, INFO
from script_core.twin_luma_history import IDX


def lookup(bank, ordinal, policy):
    if policy not in ("G", "A", "I"):
        raise ValueError("policy")
    core = bank.core
    stamp, _, _, length = core.at(ordinal)
    start = max(ordinal - length + 1, core.header[5] - CAP)
    options = [(i, 0, j) for j, i in enumerate(bank.sites()) if start <= i <= ordinal]
    options.extend(
        (i, 1, j) for j, (i, t, _) in enumerate(core.winners()) if start <= i <= ordinal
    )
    if not options:
        return None, None
    i, full, j = max(options)
    if policy == "A" and stamp - core.at(i)[0] > 1:
        return None, None
    if policy == "I":
        distance = 0
        for k in range(i + 1, ordinal + 1):
            distance += core.at(k)[1]
            if distance >= 24 * Y:
                return None, None
    image = (
        core.data[slot(j) + INFO.size : slot(j + 1)]
        if full
        else bank.buf(j)[IDX.size :]
    )
    return i, bytes(image)
