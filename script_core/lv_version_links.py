"""Find a surviving direct observation of an inferred version, never a future image."""

from script_core.lv_journal import COUNT, CAP


def resolve(state, field, as_of=None):
    snap = state.snapshot(as_of)
    version = snap["fields"][field]
    i = snap["ordinal"]
    j = list(state.words()).index(field)
    value = state.at(i)[6 + j]
    hit = None
    if value:
        n = state.header[2]
        earliest = max(1, n - CAP + 1, version["valid_from"] or 0)
        sites = sorted(
            (state.images.info(k)[0] for k in range(min(COUNT, n))), reverse=True
        )
        for k in sites:
            if k > i or k < earliest - 1:
                continue
            for end in (k + 1, k):
                if not earliest <= end <= i:
                    continue
                a, b = state.at(end - 1), state.at(end)
                if not b[-1] and a[1 + j] == b[1 + j] == b[6 + j] == value:
                    hit = dict(
                        ordinal=k, ms=state.at(k)[0], support_pair=[end - 1, end]
                    )
                    break
            if hit:
                break
    return dict(
        source=snap["source"],
        as_of=i,
        field=field,
        value=version["inferred"],
        valid_from=version["valid_from"],
        invalidated_at=version["invalidated_at"],
        image=hit,
    )
