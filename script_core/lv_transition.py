"""Trace the two sides of a confirmed category change in a sealed packed journal."""

from script_core.lv_journal import CAP, HEADER
from script_core.lv_mixed import Mixed, FULL, COUNT
from script_core.lv_mini import Mini, COUNT as SMALL_COUNT


def inventory(store, full_only=False):
    if not store.info[0]:
        raise ValueError("requires sealed state")
    if isinstance(store, Mixed):
        k = FULL if full_only else COUNT
    elif type(store) is Mini and not full_only:
        k = SMALL_COUNT
    else:
        raise ValueError("unsupported bank")
    return {store.ordinal(j): j for j in range(min(k, store.header[2]))}


def _trace(store, field, at, live, retrospective=False):
    """Internal batch query with a per-bank ephemeral ordinal map."""
    _, source, n, _ = store.header
    first = max(0, n - CAP)
    if not first < at < n:
        raise LookupError("expired or missing predecessor")
    fields = store.words()
    labels = fields[field]
    j = list(fields).index(field)
    before = store.at(at - 1)
    now = store.at(at)
    x, y = before[6 + j], now[6 + j]
    if not x or x == y:
        raise ValueError("expected confirmed version closure")
    cause = "reset" if now[-1] else ("withdrawn" if y == 0 else "replacement")

    def side(t, code):
        i = t
        support = None
        last_pair = None
        while i > first:
            r = store.at(i)
            if r[-1]:
                break
            prev = store.at(i - 1)
            if r[1 + j] == prev[1 + j] == code:
                if last_pair is None:
                    last_pair = [i - 1, i]
                if support is None:
                    for idx in (i, i - 1):
                        if idx in live:
                            support = dict(
                                ordinal=idx,
                                ms=store.at(idx)[0],
                                pair=[i - 1, i],
                                quality=(
                                    "large"
                                    if isinstance(store, Mixed) and live[idx] < FULL
                                    else "small"
                                ),
                            )
                            break
            if prev[6 + j] != code:
                break
            i -= 1
        start = None if i == first and not store.at(i)[-1] else i
        return dict(
            code=code,
            value=labels[code],
            valid_from=start,
            through=t,
            last_pair=last_pair,
            image=support,
            status=(
                "available"
                if support
                else "missing_image" if last_pair else "expired_history"
            ),
        )

    old = side(at - 1, x)
    old["invalidated_at"] = at
    new = None
    if y:
        t = at
        if retrospective:
            while t + 1 < n:
                nxt = store.at(t + 1)
                if nxt[-1] or nxt[6 + j] != y:
                    break
                t += 1
        new = side(t, y)
        assert new["valid_from"] == at
    return dict(
        source=source.rstrip(b"\0").decode(),
        field=field,
        ordinal=at,
        ms=now[0],
        observation=labels[now[j + 1]],
        cause=cause,
        old=old,
        new=new,
        retrospective=retrospective,
    )


def trace(store, field, at, *, retrospective=False, full_only=False, images=False):
    live = inventory(store, full_only)
    result = _trace(store, field, at, live, retrospective)
    if images:
        for name in ("old", "new"):
            side = result[name]
            if side and side["image"]:
                item = side["image"]
                packet = store.slot(live[item["ordinal"]])[4:]
                ms, n = HEADER.unpack_from(packet)
                if ms != item["ms"] or not 0 < n <= len(packet) - 776:
                    raise ValueError("bad link")
                item["jpeg"] = bytes(packet[8 : 8 + n])
    return result
