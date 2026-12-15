"""As-of lookup of all fields, returning direct links only and optional later invalidation."""

from script_core.lv_fastlookup import Fast, ORD, META, STRIDE, COUNT, CAP


class Trace(Fast):
    __slots__ = ()

    def query(self, i=None, *, retrospective=False):
        _, src, n, _ = self.header
        first = max(n - CAP, 0)
        if i is None:
            i = n - 1
        if not first <= i < n:
            raise LookupError("expired or future")
        slots = {
            ORD.unpack_from(self.images.data, META.size + j * STRIDE)[0]: j
            for j in range(min(n, COUNT))
        }

        def picture(k, r):
            if k not in slots:
                return None
            if (
                ORD.unpack_from(self.images.data, META.size + slots[k] * STRIDE + 4)[0]
                != r[0]
            ):
                raise ValueError("time mismatch")
            return k

        row = self.at(i)
        names = self.words()
        current = row[1:6]
        state = row[6:11]
        active = {j for j, v in enumerate(state) if v}
        start = [None] * 5
        latest = [None] * 5
        support = [None] * 5
        recent = [current]
        t = i
        r = row
        while t > first and not r[-1] and (active or len(recent) < 4):
            prev = self.at(t - 1)
            if len(recent) < 4:
                recent.append(prev[1:6])
            for j in tuple(active):
                if r[j + 1] == prev[j + 1] == state[j]:
                    if latest[j] is None:
                        latest[j] = [t - 1, t]
                    if support[j] is None:
                        for k, val in ((t, r), (t - 1, prev)):
                            if picture(k, val) is not None:
                                support[j] = dict(ordinal=k, ms=val[0], pair=[t - 1, t])
                                break
                if prev[j + 6] != state[j]:
                    start[j] = t
                    active.remove(j)
            t -= 1
            r = prev
        result = {}
        for j, (field, words) in enumerate(names.items()):
            a, b = current[j], state[j]
            observed = [v[j] for v in recent]
            conflict = bool(b and a != b)
            forecast = b if conflict and observed.count(b) > observed.count(a) else a
            result[field] = dict(
                observation=words[a],
                observation_code=a,
                belief=words[b] if b else None,
                belief_code=b,
                forecast=words[forecast],
                forecast_code=forecast,
                valid_from=start[j],
                latest_pair=latest[j],
                belief_image=support[j],
                status=(
                    "unconfirmed" if not b else "disputed" if conflict else "consistent"
                ),
                trace=(
                    "unconfirmed"
                    if not b
                    else (
                        "available"
                        if support[j]
                        else "image_evicted" if latest[j] else "history_expired"
                    )
                ),
            )
        if retrospective:
            pending = {j for j, v in enumerate(state) if v}
            fields = list(result.values())
            for field in fields:
                field["invalidated"] = None
            for k in range(i + 1, n):
                if not pending:
                    break
                nextrow = self.at(k)
                for j in tuple(pending):
                    v = nextrow[6 + j]
                    if nextrow[-1] or v != state[j]:
                        fields[j]["invalidated"] = dict(
                            ordinal=k,
                            ms=nextrow[0],
                            cause=(
                                "reset"
                                if nextrow[-1]
                                else "replacement" if v else "withdrawn"
                            ),
                        )
                        pending.remove(j)
        return dict(
            source=src.rstrip(b"\0").decode(),
            ordinal=i,
            ms=row[0],
            observation_image=picture(i, row),
            fields=result,
        )
