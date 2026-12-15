"""Resolve a locked pilot or non-overlapping replication manifest by hash."""

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    capture: str
    delay: str
    chunks: tuple
    arrivals: int
    questions: int
    eligible: int

    @property
    def videos(self):
        return sum(n for _, n in self.chunks)


PILOT = Profile(
    "ab85195fa490188db19d4e48dfcac02cc8e8194c2a7a72693fd52a34ccb97c79",
    "d8cad1f2574d36de07b985b1133ea7cbab88aef69e4b7363a9b6d4b14a74e61d",
    (("014", 14), ("007", 5)),
    54754,
    267,
    133,
)
REPLICA_SHA = "d84df52ea0fe4d2f0f2dcdb6e69aa93ddc810a0bf261b52d0c46f550ea37b2c5"
REPLICA = Profile(REPLICA_SHA, REPLICA_SHA, (("011", 12), ("010", 9)), 87658, 329, 195)


def profile(folder, stage="delay"):
    if stage not in ("capture", "delay"):
        raise ValueError("bad protocol stage")
    digest = hashlib.sha256((folder / "design.json").read_bytes()).hexdigest()
    for obj in (PILOT, REPLICA):
        if digest == getattr(obj, stage):
            return obj
    raise ValueError("wrong design for " + stage)
