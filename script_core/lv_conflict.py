"""Read a confirmed version and its competing observation without conflating their evidence."""

from script_core.lv_mini import COUNT
from script_core.lv_journal import CAP


def inspect_field(store, field, i=None, *, retrospective=False):
    """A version as of i. Picture availability always describes the store at query time."""
    _, source, n, _ = store.header
    if i is None:
        i = n - 1
    if i < max(0, n - CAP) or i >= n:
        raise LookupError("expired or future")
    fields = store.words()
    labels = fields[field]
    j = list(fields).index(field)
    row = store.at(i)
    current, belief = row[1 + j], row[6 + j]
    recent = []
    for k in range(i, max(-1, n - CAP - 1, i - 4), -1):
        r = store.at(k)
        recent.append(r[1 + j])
        if r[-1]:
            break
    conflict = bool(belief and current != belief)
    forecast = (
        belief if conflict and recent.count(belief) > recent.count(current) else current
    )
    live = {store.ordinal(k) for k in range(min(n, COUNT))}
    first = max(0, n - CAP)
    start = i
    pair = None
    support = None
    while True:
        r = store.at(start)
        if r[-1] or start == first:
            if not r[-1]:
                start = None
            break
        prev = store.at(start - 1)
        if belief and r[1 + j] == prev[1 + j] == belief:
            if pair is None:
                pair = [start - 1, start]
            if support is None:
                for t in [start, start - 1]:
                    if t in live:
                        support = dict(
                            ordinal=t, ms=store.at(t)[0], pair=[start - 1, start]
                        )
                        break
        if prev[6 + j] != belief:
            break
        start -= 1
    item = dict(
        source=source.rstrip(b"\0").decode(),
        ordinal=i,
        ms=row[0],
        field=field,
        observation=labels[current],
        observation_code=current,
        observation_image=i if i in live else None,
        belief=labels[belief] if belief else None,
        belief_code=belief,
        valid_from=start if belief else None,
        status=(
            "unconfirmed" if not belief else ("disputed" if conflict else "consistent")
        ),
        forecast_code=forecast,
        forecast=labels[forecast],
        latest_pair=pair,
        belief_image=support,
        trace=(
            "unconfirmed"
            if not belief
            else (
                "available"
                if support
                else "image_evicted" if pair else "history_expired"
            )
        ),
    )
    if retrospective:
        end = None
        if belief:
            for t in range(i + 1, n):
                new = store.at(t)
                if new[-1] or new[6 + j] != belief:
                    end = dict(
                        ordinal=t,
                        ms=new[0],
                        cause=(
                            "reset"
                            if new[-1]
                            else "withdrawn" if not new[6 + j] else "replacement"
                        ),
                    )
                    break
        item["invalidated"] = end
    return item
