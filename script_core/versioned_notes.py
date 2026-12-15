"""Prefix-only visual evidence and versioned model observations."""

import json, re, struct, zlib
import numpy as np
from script_core.packet_key8 import Key8, ROOM, SMALL, HEADER
from script_core.online_retention import spread

HEAD = struct.Struct("<4s32sIII")
ID = struct.Struct("<I")
COUNT = 128
WIDTH = SMALL + ID.size
LATEST = HEAD.size + COUNT * WIDTH
LOG = LATEST + SMALL - ROOM
MAGIC = b"VN01"
PERSON = {
    "man",
    "woman",
    "boy",
    "girl",
    "person",
    "singer",
    "performer",
    "athlete",
    "child",
    "player",
    "dancer",
    "host",
    "chef",
    "gymnast",
    "soldier",
    "presenter",
    "actor",
    "musician",
    "worker",
    "driver",
    "artist",
    "speaker",
}
REL = re.compile(
    r"^(holding|wearing|carrying|using|playing|looking at|sitting on|standing on) (.+)$"
)


def norm(s):
    return " ".join(s.casefold().split())


def subject(s):
    s = norm(s)
    if not s or re.search(
        r"[,/&;]|\b(and|or|two|three|four|several|many|multiple|men|women|children|people|group|crowd|couple|team|pair|family|audience|none|unknown)\b|\d",
        s,
    ):
        return None
    parts = s.split()
    if sum(word in PERSON for word in parts) > 1:
        return None
    if parts[0] in ("a", "an", "the"):
        parts = parts[1:]
    if not parts or parts[0].endswith("s"):
        return None
    if parts[0] not in PERSON and (len(parts) > 2 or parts[-1].endswith("s")):
        return None
    return " ".join(parts)


def facts(row):
    i, ms, episode, fields = row
    scene, mention, action, text = map(norm, fields)
    phrase = subject(mention)
    agent = phrase and bool(PERSON.intersection(phrase.split()[:2]))
    pose = re.findall(r"\b(seated|sitting|standing|lying)\b", action)
    vals = {"sitting" if p == "seated" else p for p in pose}
    posture = (
        next(iter(vals))
        if len(vals) == 1 and not re.search(r"\b(not|no|possibly|maybe|or)\b", action)
        else None
    )
    relation = REL.fullmatch(action.split(",")[0])
    claim = None
    if (
        agent
        and relation
        and not re.search(
            r"\b(no|not|unknown|something|nothing|object|objects|possibly)\b",
            relation[2],
        )
    ):
        claim = (phrase, relation[1], relation[2])
    return dict(
        ordinal=i,
        ms=ms,
        model_observation=tuple(fields),
        scene=scene,
        subject_phrase=phrase,
        local_episode=episode,
        association_inferred=episode is not None and i != episode,
        posture=posture if agent else None,
        candidate_relation=claim,
    )


def compress(rows):
    return zlib.compress(
        json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode(), 1
    )


class VersionedNotes:
    __slots__ = ("state",)

    def __init__(self, source, limit):
        key = source.encode()
        if not 0 < len(key) <= 32 or b"\0" in key or not 512 <= limit <= 2**20 - LOG:
            raise ValueError("source or budget")
        self.state = bytearray(LOG + limit)
        HEAD.pack_into(self.state, 0, MAGIC, key, limit, 0, 0)

    @property
    def header(self):
        magic, key, limit, n, z = HEAD.unpack_from(self.state)
        if (
            magic != MAGIC
            or LOG + limit != len(self.state)
            or z > limit
            or bool(n) != bool(z)
        ):
            raise ValueError("header")
        return key.rstrip(b"\0").decode(), limit, n, z

    def rows(self):
        _, _, n, z = self.header
        return json.loads(zlib.decompress(self.state[LOG : LOG + z])) if n else []

    @classmethod
    def restore(cls, buf):
        if not LOG + 512 <= len(buf) <= 2**20:
            raise ValueError("size")
        w = cls.__new__(cls)
        w.state = bytearray(buf)
        key, limit, n, z = w.header
        rows = w.rows()
        if n and (not rows or [r[0] for r in rows] != list(range(n - len(rows), n))):
            raise ValueError("prefix")
        if any(w.state[LOG + z :]):
            raise ValueError("padding")
        seen = {r[0]: r[1] for r in rows}
        last = -1
        for j, i in enumerate(spread(n, COUNT)):
            pos = HEAD.size + j * WIDTH
            if ID.unpack_from(buf, pos)[0] != i:
                raise ValueError("slot id")
            t, size = HEADER.unpack_from(buf, pos + ID.size)
            if t <= last or seen.get(i, t) != t:
                raise ValueError("clock")
            Key8.verify_record(buf, pos + ID.size, SMALL, size)
            last = t
        if any(w.state[HEAD.size + min(n, COUNT) * WIDTH : LATEST]):
            raise ValueError("vacant")
        return w

    def push(self, packet, fields):
        source, limit, n, _ = self.header
        if (
            len(packet) != SMALL
            or len(fields) != 4
            or not all(isinstance(t, str) for t in fields)
        ):
            raise ValueError("bad record")
        ms, size = HEADER.unpack_from(packet)
        Key8.verify_record(packet, 0, SMALL, size)
        rows = self.rows()
        phrase = subject(fields[1])
        episode = n if phrase else None
        if rows:
            _, last, old, prev = rows[-1]
            if ms <= last:
                raise ValueError("clock")
            if (
                phrase
                and old is not None
                and phrase == subject(prev[1])
                and norm(fields[0])
                and norm(fields[0]) == norm(prev[0])
                and ms - last <= 45000
            ):
                a = np.frombuffer(packet[ROOM:], np.int8).astype(float)
                b = np.frombuffer(self.state[LATEST:LOG], np.int8).astype(float)
                if a @ b >= 0.8 * np.linalg.norm(a) * np.linalg.norm(b):
                    episode = old
        rows.append([n, ms, episode, list(fields)])
        raw = compress(rows)
        while len(raw) > limit and len(rows) > 1:
            rows.pop(0)
            raw = compress(rows)
        if len(raw) > limit:
            raise ValueError("single observation exceeds budget")
        sites = spread(n + 1, COUNT)
        if sites[-1] == n:
            if n >= COUNT:
                victim = next(
                    j for j, i in enumerate(spread(n, COUNT)) if i not in sites
                )
                start = HEAD.size + victim * WIDTH
                memoryview(self.state)[start : LATEST - WIDTH] = memoryview(self.state)[
                    start + WIDTH : LATEST
                ]
            start = HEAD.size + min(n, COUNT - 1) * WIDTH
            self.state[start : start + WIDTH] = ID.pack(n) + packet
        self.state[LATEST:LOG] = packet[ROOM:]
        self.state[LOG:] = raw.ljust(limit, b"\0")
        HEAD.pack_into(self.state, 0, MAGIC, source.encode(), limit, n + 1, len(raw))

    def evidence(self, i):
        _, _, n, _ = self.header
        sites = spread(n, COUNT)
        if i not in sites:
            return None
        start = HEAD.size + WIDTH * sites.index(i)
        if ID.unpack_from(self.state, start)[0] != i:
            raise ValueError("stale id")
        return bytes(self.state[start + ID.size : start + WIDTH])

    def history(self, as_of=None, episode=None, mention=None):
        source, _, n, _ = self.header
        stop = n - 1 if as_of is None else as_of
        if stop >= n or stop < 0:
            raise IndexError(stop)
        rows = self.rows()
        if stop < rows[0][0]:
            raise LookupError("expired history")
        sites = set(spread(n, COUNT))
        out = []
        previous = {}
        poses = {}
        for row in rows:
            if row[0] > stop:
                break
            f = facts(row)
            e = f["local_episode"]
            if episode is not None and e != episode:
                continue
            if mention is not None and norm(mention) != f["subject_phrase"]:
                continue
            prev = previous.get(e) if e is not None else None
            f.update(
                source=source,
                image_live=row[0] in sites,
                episode_origin_expired=e is not None and e < rows[0][0],
                active_at_snapshot=row[0] == stop,
                description_change=(
                    None
                    if prev is None
                    else norm(prev["model_observation"][2]) != norm(row[3][2])
                ),
                superseded_by=None,
                conflicts_with=None,
            )
            if e is not None:
                previous[e] = f
                if f["posture"]:
                    prior = poses.setdefault(e, [])
                    if prior and prior[-1]["posture"] != f["posture"]:
                        f["conflicts_with"] = prior[-1]["ordinal"]
                        for state in prior:
                            state["superseded_by"] = row[0]
                        prior.clear()
                    prior.append(f)
            out.append(f)
        return out

    def latest(self, mention, as_of=None):
        """Last matching observation, explicitly stale if the episode has ended."""
        seen = self.history(as_of=as_of, mention=mention)
        if not seen:
            return None
        return seen[-1]

    def relationships(self, verb, as_of=None):
        return [
            f
            for f in self.history(as_of=as_of)
            if f["candidate_relation"] and f["candidate_relation"][1] == norm(verb)
        ]
