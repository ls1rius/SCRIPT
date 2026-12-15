"""Category-guided query rewriting (Med-R2 style) for evidence scoring.

Each EgoSchema question has one or more categories (lmms-lab `categories.json`).
A rewrite turns the question into a search focus following the category's
requirement. Two conditions:
  rewrite_question_only  the model sees the question only
  rewrite_with_options   the model also sees all five options
The rewrite never sees observations, the answer or the gold label. It is used
only as extra text next to the original question when observations are scored.
"""
import json
import re

from .schemas import record, short_text, validate_output

VERSION = 'query-rewrite-by-category-v1'
OPERATION = 'query_rewrite'
CONDITIONS = ('rewrite_question_only', 'rewrite_with_options')
MAX_CHARS = 400
CATEGORY_FILE = '/mnt/ssd1/public/VideoAgent/EgoSchema/egoschema/categories.json'

CATEGORIES = {
    1: ('purpose/summary',
        "Name C's overall activity. Look for actions that recur across the whole video and for the final "
        'product or outcome; ignore one-off details. Evidence should cover the whole video.'),
    2: ('character interaction',
        'Name the people involved (C, a man, a woman, ...). Look for what the other people do, what they say '
        'or hand to C, how C responds, and how their actions correspond or divide the work.'),
    3: ('tool/object use',
        'Name the target objects or tools. Look for every time each one is picked up, used and put down, '
        'what it is used for, and how it relates to other objects.'),
    4: ('key action/moment',
        'Name the task and its key steps. Look for actions that change the progress of the task (adjusting, '
        'fixing, completing), with when they happen and their details.'),
    5: ('change/comparison',
        'Name the stages or the dividing event to compare. Look separately for the main activity, purpose or '
        'intensity in each stage, keeping the time order.'),
}

PROMPT = """You prepare a search focus for finding evidence in time-stamped narrations of a first-person video.
The camera wearer is called C. You do not see the video or the narrations.
Rewrite the question into one short search focus that follows the given category requirements:
which people, objects, actions and time spans to look for. Use only information given to you.
Do not answer the question, do not choose or rank options, and do not state anything as a fact about the video.
If options are given, you may name the specific things that differ between them so they can be checked,
but name all alternatives evenly. Return JSON {"focus": "..."} in English, at most 400 characters."""


def load_categories(path=CATEGORY_FILE):
    with open(path) as stream:
        return {row[1]: list(row[3]) for row in json.load(stream)}


def request(question, category_ids, options=None):
    value = dict(question=question,
                 categories=[CATEGORIES[c][0] for c in category_ids],
                 requirements=[CATEGORIES[c][1] for c in category_ids])
    if options is not None:
        value['options'] = list(options)
    return value


def validate_request(condition, value):
    allowed = {'question', 'categories', 'requirements'}
    if condition == 'rewrite_with_options':
        allowed = allowed | {'options'}
        if len(value.get('options', ())) != 5:
            raise ValueError('Rewrite with options needs all five options')
    elif condition != 'rewrite_question_only':
        raise ValueError('Unknown rewrite condition: ' + str(condition))
    if set(value) != allowed:
        raise ValueError(f'Rewrite request fields {sorted(value)} do not match {condition}')
    if not value['categories'] or len(value['categories']) != len(value['requirements']):
        raise ValueError('Rewrite request needs aligned categories and requirements')


def schema(_request=None):
    return record({'focus': short_text(MAX_CHARS)})


def messages(value):
    return [dict(role='system', content=PROMPT), dict(role='user', content=json.dumps(value, ensure_ascii=False))]


def focus(output):
    validate_output(output, schema())
    text = output['focus'].strip()
    if not text:
        raise ValueError('Empty rewrite')
    return text


def scoring_question(question, text):
    """Question field shown to the observation scorer."""
    return f'{question}\nSearch focus: {text}'


STOP = set('''a an the and or of to in on at by for with from into onto about as is are was were be been being
this that these those it its his her their they them he she c c's you your what which who whom how why when where
do does did done video throughout overall entire whole during while also any all each every both other some
look name find search focus evidence time times stage stages action actions activity activities person people
there here than then so such not no can could would should may might will over after before'''.split())


def content_words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP}


def option_leak(question, options, text):
    """Content words of a rewrite that occur in the options but not in the question."""
    from_options = set().union(*(content_words(o) for o in options)) - content_words(question)
    leaked = sorted(content_words(text) & from_options)
    return dict(words=leaked, count=len(leaked))
