"""Observe original VideoTree calls without changing prompts, decoding or parsing."""
from copy import deepcopy
import json
from pathlib import Path
import time


def write(path, value):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


class ObservedModel:
    """Keep Qwen.forward intact; observe actual generate tensors, including retries.

    A relevance parser can raise AFTER generation. Counting only returned `info`
    would lose those tokens. The generate observer records them before parsing.
    Synchronization bounds generation time; raw-file I/O is outside forward time.
    """
    def __init__(self, qa, synchronize=None):
        self.qa = qa
        self.max_new_tokens = qa.max_new_tokens
        self.synchronize = synchronize or (lambda: None)
        self.original_generate = qa.model.generate
        self.qa.model.generate = self.generate
        self.events = []
        self.current = None
        self.target = None
        self.stage = None
        self.deadline = None

    def set_post_process_fn(self, function):
        self.qa.set_post_process_fn(function)

    def begin(self, target, stage, deadline):
        self.target, self.stage, self.deadline = Path(target), stage, deadline

    def generate(self, *args, **kwargs):
        ids = kwargs.get('input_ids', args[0] if args else None)
        if ids is None or ids.shape[0] != 1:
            raise ValueError('Original VideoTree measurement requires batch size one')
        # Copy exact inputs before timing GPU generation; no re-tokenization.
        row = dict(input_ids=ids[0].tolist(), input_tokens=int(ids.shape[1]),
                   output_tokens=None, output_ids=None, raw_text=None, error=None)
        self.current['generations'].append(row)
        self.synchronize()
        began = time.monotonic()
        try:
            output = self.original_generate(*args, **kwargs)
            self.synchronize()
            row['generation_seconds'] = time.monotonic() - began
            tokens = output[0, ids.shape[1]:]
            row.update(output_tokens=int(len(tokens)), output_ids=tokens.tolist(),
                       raw_text=self.qa.tokenizer.decode(tokens, skip_special_tokens=True).strip())
            return output
        except Exception as exc:
            self.synchronize()
            row.update(generation_seconds=time.monotonic() - began,
                       error=dict(type=type(exc).__name__, message=str(exc)))
            raise

    def forward(self, head, prompts):
        if self.current is not None:
            raise RuntimeError('Nested VideoTree forward call')
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError('VideoTree stage deadline reached before call')
        if self.deadline is not None:
            from .backend import deadline_stopping_criteria
            self.qa.stopping_criteria = deadline_stopping_criteria(self.deadline)
        event = dict(stage=self.stage, head=head, prompts=deepcopy(prompts),
                     generations=[], prediction=None, error=None)
        self.current = event
        self.synchronize()
        began = time.monotonic()
        try:
            prediction, info = self.qa.forward(head, prompts)
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise TimeoutError('VideoTree stage deadline reached during generation')
            event['prediction'] = prediction
            event['returned_usage'] = {k: info[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
            return prediction, info
        except Exception as exc:
            event['error'] = dict(type=type(exc).__name__, message=str(exc))
            raise
        finally:
            self.synchronize()
            event['forward_seconds'] = time.monotonic() - began
            self.current = None
            self.events.append(event)
            if self.target is not None:
                write(self.target / 'raw_calls' / f'{len(self.events):04d}.json', event)


def call_totals(events):
    generations = [g for e in events for g in e['generations']]
    return dict(forward_calls=len(events), generation_calls=len(generations),
                input_tokens=sum(g['input_tokens'] for g in generations),
                output_tokens=sum(g['output_tokens'] or 0 for g in generations),
                output_tokens_complete=all(g['output_tokens'] is not None for g in generations),
                generation_seconds=sum(g['generation_seconds'] for g in generations),
                forward_seconds=sum(e['forward_seconds'] for e in events),
                parser_error_calls=sum(bool(e['error']) and all(not g['error'] for g in e['generations'])
                                       for e in events))


def run_case(packet, model, target, on_stage=None):
    """Same original width, depth and QA adapters as the archived local baseline."""
    from .videotree_tools import run_width, run_depth, explicit_qa_answer
    from .compatibility import qa_inputs
    from prompts import update_pred_response
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    first_event = len(model.events)
    question = packet['question']
    query = dict(id=question['question_id'], question=question['question'], options=question['options'])
    result = dict(question_id=query['id'], answer=None, error=None, fatal=False,
                  stages={}, parser_fallback=False)
    start = time.monotonic()

    def stage(name, allowance, function):
        began = time.monotonic()
        model.begin(target, name, began + allowance)
        if on_stage:
            on_stage(name, allowance)
        try:
            return function()
        finally:
            model.synchronize()
            result['stages'][name] = dict(processing_seconds=time.monotonic() - began)

    try:
        width = stage('width', 600, lambda: run_width(dict(query=query,
            captions=[c['text'] for c in packet['captions']], duration=len(packet['captions']),
            feature_uri=packet['feature_uri']), model, 'cuda', 0))
        write(target / 'width.json', width)
        depth = stage('depth', 150, lambda: run_depth(dict(feature_uri=packet['feature_uri'],
            width=width['width'], relevance=width['relevance'])))
        write(target / 'depth.json', depth)
        selected = sorted(set(depth['selected_seconds']))
        if not selected or not set(selected) <= set(range(len(packet['captions']))):
            raise ValueError('Invalid original VideoTree selected seconds')
        inputs = qa_inputs(query, packet['captions'], selected)
        write(target / 'qa_inputs.json', inputs)
        model.set_post_process_fn(update_pred_response)
        prediction, info = stage('qa', 150, lambda: model.forward(inputs['head'], inputs['prompts']))
        if prediction not in range(5):
            prediction = explicit_qa_answer(info['response'])
            result['parser_fallback'] = prediction in range(5)
        if prediction not in range(5):
            raise ValueError('Original VideoTree QA did not produce a legal answer')
        result.update(answer=str(prediction), selected_seconds=selected, response=info['response'])
    except Exception as exc:
        # The original local baseline counts invalid relevance/answer parsing as
        # question errors. Infrastructure faults stop this new run without retry.
        expected = isinstance(exc, ValueError) and (
            str(exc).startswith('Invalid relevance scores for ') or
            str(exc) == 'Original VideoTree QA did not produce a legal answer')
        result.update(error=dict(type=type(exc).__name__, message=str(exc)), fatal=not expected)
    finally:
        events = model.events[first_event:]
        for name, values in result['stages'].items():
            values.update(call_totals([e for e in events if e['stage'] == name]))
        result.update(processing_seconds=sum(v['processing_seconds'] for v in result['stages'].values()),
                      case_wall_seconds=time.monotonic() - start, usage=call_totals(events))
        write(target / 'result.json', result)
    return result


def summarize(rows, ids, labels):
    """All-attempt totals plus separately denominated successful final QA means."""
    import statistics
    present = [rows[u] for u in ids if u in rows]
    good = [r for r in present if r['error'] is None]
    finals = [r['stages']['qa'] for r in present if 'qa' in r['stages']]
    correct = sum(r['error'] is None and r['answer'] == str(labels[r['question_id']]) for r in present)
    def mean(values):
        values = list(values)
        return statistics.mean(values) if values else None
    return dict(planned=len(ids), completed=len(present), successful=len(good),
                errors=sum(r['error'] is not None for r in present), correct=correct,
                complete=len(present) == len(ids),
                accuracy_among_completed=correct / len(present) if present else None,
                accuracy=correct / len(ids) if len(present) == len(ids) else None,
                mean_input_tokens=mean(r['usage']['input_tokens'] for r in present),
                mean_output_tokens=mean(r['usage']['output_tokens'] for r in present),
                mean_processing_seconds=mean(r['processing_seconds'] for r in present),
                mean_case_wall_seconds=mean(r['case_wall_seconds'] for r in present),
                final_qa_attempts=len(finals), successful_final_qa=len(good),
                mean_final_qa_input_tokens=mean(r['stages']['qa']['input_tokens'] for r in good),
                mean_final_qa_output_tokens=mean(r['stages']['qa']['output_tokens'] for r in good),
                mean_final_qa_seconds=mean(r['stages']['qa']['forward_seconds'] for r in good),
                mean_final_qa_generation_seconds=mean(r['stages']['qa']['generation_seconds'] for r in good),
                mean_width_seconds=mean(r['stages']['width']['processing_seconds'] for r in present),
                total_input_tokens=sum(r['usage']['input_tokens'] for r in present),
                total_output_tokens=sum(r['usage']['output_tokens'] for r in present),
                tokens_complete=all(r['usage']['output_tokens_complete'] for r in present),
                mean_depth_seconds=mean(r['stages']['depth']['processing_seconds'] for r in present
                                        if 'depth' in r['stages']),
                parser_fallbacks=sum(r['parser_fallback'] for r in present))
