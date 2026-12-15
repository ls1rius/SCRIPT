"""Accuracy by EgoSchema question category, across finished replays. CPU only.

Categories come from lmms-lab EgoSchema `categories.json` (multi-label; names
below are descriptive labels given from the questions, not from the release).
Human narrations: the official Ego4D replay when it is complete, otherwise the
earlier EgoClip 399 + VideoRecap 69 replays.

  python script/report_question_categories.py [--out report.json]
"""
import argparse
import glob
import json
from pathlib import Path

DATA = Path('/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema')
WORK = Path('/mnt/ssd2/hli/work/workdirs/VideoAgent')
OFFICIAL = WORK / 'ego4d-official-narrations/reader-replay-500'
OLD_NARRATION = [WORK / 'Q4-narration-replay-399-20261112-r1', WORK / 'Q4-narration-replay-69-20261112-r1']
NAMES = {1: 'purpose/summary', 2: 'character interaction', 3: 'tool/object use',
         4: 'key action/moment', 5: 'change/comparison'}


def argmax(scores):
    return max(range(len(scores)), key=scores.__getitem__)


def letter_arms(gold):
    """{arm: {question: correct}} from single-forward letter scoring runs."""
    arms = {}
    for path in glob.glob(str(WORK / 'frame-probe-A-500-20261113-r1/runs/*/scores.json')):
        value = json.load(open(path))
        q = value['question_id']
        for arm, name in (('text', 'lavila_kept'), ('frames_only', 'frames16'), ('text_frames', 'lavila_kept+frames16')):
            arms.setdefault(name, {})[q] = argmax(value[arm]['raw']) == gold[q]
    for path in glob.glob(str(WORK / 'vlm-captions-C-500-20261114-r1-s*/runs/*/scores.json')):
        value = json.load(open(path))
        q = value['question_id']
        for arm, name in (('qcap', 'qwen_captions'), ('qcap_frames', 'qwen_captions+frames16')):
            scores = value[arm]['raw'] if isinstance(value[arm], dict) else value[arm]
            arms.setdefault(name, {})[q] = argmax(scores) == gold[q]
    return arms


def replay_arms(roots, gold, rename):
    arms = {}
    for root in roots:
        for arm, name in rename.items():
            for path in glob.glob(str(root / 'runs' / '*' / (arm + '.json'))):
                q = Path(path).parent.name
                arms.setdefault(name, {})[q] = int(json.load(open(path))['selected_option']) == gold[q]
    return arms


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    gold = {q: v['truth'] for q, v in json.load(open(DATA / 'subset_anno.json')).items()}
    categories = {row[1]: row[3] for row in json.load(open(DATA / 'categories.json'))}
    arms = letter_arms(gold)
    official_done = (OFFICIAL / 'report.json').exists() and json.load(open(OFFICIAL / 'report.json')).get('complete')
    rename = {'question_only': 'question_only', 'full180_time': 'lavila_all180', 'human_both': 'human_narration'}
    if official_done:
        arms.update(replay_arms([OFFICIAL], gold, rename))
        narration_source = 'official Ego4D narrations (Lab22), 500 questions'
    else:
        arms.update(replay_arms(OLD_NARRATION, gold, rename))
        narration_source = 'EgoClip 399 + VideoRecap 69 (official replay not complete yet)'
    table = {}
    for cat in [*NAMES, 'all']:
        members = [q for q in gold if cat == 'all' or cat in categories[q]]
        row = dict(questions=len(members))
        for arm, results in arms.items():
            done = [q for q in members if q in results]
            right = sum(results[q] for q in done)
            row[arm] = dict(correct=right, of=len(done), accuracy=right / len(done) if done else None)
        table[NAMES.get(cat, cat)] = row
    value = dict(narration_source=narration_source, category_source=str(DATA / 'categories.json'),
                 multi_label_questions=sum(len(v) > 1 for v in categories.values()), by_category=table,
                 caution='Public 500 used repeatedly; diagnostic. Single-forward letter argmax for frame/caption arms, '
                         'greedy strict-letter generation for replay arms. No significance tests per category.')
    order = list(arms)
    print('narration source:', narration_source)
    print('category'.ljust(22), 'n'.rjust(4), *[name[:16].rjust(17) for name in order])
    for name, row in table.items():
        cells = [f"{row[arm]['correct']}/{row[arm]['of']}={100 * row[arm]['accuracy']:.0f}%" if row[arm]['of'] else '-'
                 for arm in order]
        print(name.ljust(22), str(row['questions']).rjust(4), *[c.rjust(17) for c in cells])
    if a.out:
        a.out.write_text(json.dumps(value, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
