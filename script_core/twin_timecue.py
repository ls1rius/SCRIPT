"""Two-image selection from chronological peak-source metadata."""

import re


def cue(question):
    q = question.lower()
    if re.search(r"\b(start|beginning|opening|first shot)\b", q):
        return "O"
    if re.search(r"\bsecond\b", q):
        return "T"
    if re.search(r"\b(earlier|before)\b", q):
        return "E"
    return "L"


def plans(headers):
    assert len(headers) == 8
    order = sorted(range(8), key=lambda j: headers[j][0])

    def strongest(ids):
        winners = sorted(ids, key=lambda j: -(headers[j][3] >> 32))[:2]
        return sorted(winners, key=lambda j: headers[j][0])

    return dict(
        O=order[:2],
        T=strongest(order[4:]),
        E=strongest(order[:4]),
        L=strongest(order),
        U=order[1:6:4],
    )
