"""Separate explicit video boundaries from relative lexical cues."""

import re

NOUN = r"(?:video|film|movie|show|clip|episode|program|documentary|game|match|ceremony|story)"
OF = r" of (?:the )?" + NOUN
AB = (
    r"(?:beginning|start|opening|first part|first half)"
    + OF
    + r"|opening (?:credits|scene|sequence)|first (?:scene|shot)|video (?:begins|starts)",
    r"(?:end|ending|closing|final part|second half|last part)"
    + OF
    + r"|closing (?:credits|scene|sequence)|last (?:scene|shot)|video (?:ends|finishes)",
)
REL = ("before|earlier|first", "after|later|last")


def route(question):
    text = " ".join(question.lower().split())
    for kind, pattern in (("absolute", AB), ("relative", REL)):
        match = [re.search(r"\b(?:" + p + r")\b", text) for p in pattern]
        if all(match):
            return "conflict", 0
        for i, m in enumerate(match, 1):
            if m:
                return kind, i
    return "other", 0
