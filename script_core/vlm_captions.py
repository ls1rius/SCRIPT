"""Plan C: replace LaViLa captions with question-agnostic narrations written by the reader VLM itself.

Qwen2.5-VL-7B looks at the clip in 10-second windows (5 frames, one every 2 s,
labeled with their second) and writes Ego4D-style narration lines
("12: C picks up a knife."). The question and options are never shown to the
captioner, so the result is an observation set like LaViLa or the human
narrations, not question-conditioned evidence.

Generated lines are parsed into reader rows on the same 1-second grid the other
caption sources use and presented through the unchanged SCRIPT reader input
builder. Text of a line is never rewritten; a line without a parsable second is
kept at its window start and counted.
"""
import re

VERSION = 'vlm-captions-C-v1'
CLIP_SECONDS = 180
WINDOW_SECONDS = 10
FRAME_STEP = 2
FRAME_HEIGHT = 364                 # sources are 360 px high; 364 is the nearest multiple of 28
BATCH_WINDOWS = 6
MAX_NEW_TOKENS = 256
PROMPT = (
    'These frames come from an egocentric (first-person) video recorded by the camera wearer, who is called C. '
    'Each frame is labeled with its time in seconds.\n'
    'Write narration lines describing what C does, and what other people do, across these frames, in time order.\n'
    'Rules:\n'
    '- One short line per distinct action, in present tense, e.g. "C picks up a knife from the table." '
    'or "A man opens the door."\n'
    '- Start every line with the second of the frame where the action is visible, then a colon, e.g. "14: C ...".\n'
    '- Name the objects, tools, materials and places that are visible.\n'
    '- Describe only what is visible. Do not guess intentions or goals.\n'
    '- Output only the lines, nothing else.')
LINE = re.compile(r'^\s*[-*•]?\s*\[?\s*(\d{1,3})\s*(?:s|sec|seconds)?\s*\]?\s*[:\-–—]\s*(.+?)\s*$')


def windows(seconds=CLIP_SECONDS, size=WINDOW_SECONDS, step=FRAME_STEP):
    return [list(range(begin, min(begin + size, seconds), step)) for begin in range(0, seconds, size)]


def frame_size(width, height):
    w = max(28, round(width * FRAME_HEIGHT / height / 28) * 28)
    return w, FRAME_HEIGHT


def parse(text, frame_seconds):
    """Lines of one window -> [(second, line_text, parsed)]. Seconds outside the window are clamped."""
    lo, hi = frame_seconds[0], frame_seconds[-1] + FRAME_STEP - 1
    out = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        m = LINE.match(raw)
        if m and m.group(2).strip():
            second, body, parsed = int(m.group(1)), m.group(2).strip(), True
            if not lo <= second <= hi:
                second, parsed = min(max(second, lo), hi), 'clamped'
        else:
            second, body, parsed = lo, raw.strip(), False
        out.append((second, body, parsed))
    return out


def rows_of(windows_out):
    """windows_out: [(frame_seconds, generated_text)] -> chronological reader rows and parse counts."""
    lines, counts = [], dict(lines=0, parsed=0, clamped=0, unparsed=0, empty_windows=0)
    for frame_seconds, text in windows_out:
        parsed = parse(text, frame_seconds)
        if not parsed:
            counts['empty_windows'] += 1
        for second, body, ok in parsed:
            counts['lines'] += 1
            counts['parsed' if ok is True else 'clamped' if ok == 'clamped' else 'unparsed'] += 1
            lines.append((second, body))
    lines.sort(key=lambda x: x[0])          # stable: keeps generation order within a second
    rows = [dict(source_id=f'V{i}', text=body, intervals=[[s, s + 1]], source_text=body, body_offset=0)
            for i, (s, body) in enumerate(lines)]
    return rows, counts


def check_rows(rows):
    """Chronological, unique ids, text not rewritten (same contract as the reader replay arms)."""
    starts = [r['intervals'][0][0] for r in rows]
    if starts != sorted(starts) or len({r['source_id'] for r in rows}) != len(rows):
        raise ValueError('Rows are not chronological or ids repeat')
    for r in rows:
        if r['source_text'][r['body_offset']:] != r['text'] or not r['text'].strip():
            raise ValueError('Caption text was rewritten or empty')
