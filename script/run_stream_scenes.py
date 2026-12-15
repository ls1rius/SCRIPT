"""Run a frozen, question-free segment writer and local text grouping baseline."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.gpu_queue import acquire, preferences
from script_core.stream_scene_trace import OBSERVE, GROUP, clips, decode, windows, reconcile


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(d, cfg, status):
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    assert torch.cuda.device_count() == 1
    start = time.monotonic()
    proc = AutoProcessor.from_pretrained(cfg['model'], local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg['model'], torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': 0}, local_files_only=True).eval()
    save(d/'environment.json', dict(load=time.monotonic()-start, torch=torch.__version__,
        transformers=transformers.__version__, model=cfg['model'], dtype='bf16'))
    def call(dest, requests, limit):
        texts, images = [], []
        for prompt, refs in requests:
            content = []
            for i, r in enumerate(refs, 1):
                with tape.open('rb') as f:
                    f.seek(r['offset'])
                    buf = f.read(r['size'])
                r['jpeg_sha'] = hashlib.sha256(buf).hexdigest()
                with Image.open(io.BytesIO(buf)) as im:
                    images.append(im.convert('RGB').resize((336,196),Image.Resampling.LANCZOS))
                content.extend([dict(type='text', text=f'Frame {i}: '), dict(type='image')])
            content.append(dict(type='text', text=prompt))
            texts.append(proc.apply_chat_template([dict(role='user', content=content)],
                                                  tokenize=False, add_generation_prompt=True))
        enc = proc(text=texts, images=images or None, padding=True, return_tensors='pt')
        save(dest.with_suffix('.input.json'), dict(requests=requests, texts=texts,
            ids=enc.input_ids.tolist(), masks=enc.attention_mask.tolist(), limit=limit))
        enc = enc.to('cuda')
        tick = time.monotonic()
        with torch.inference_mode():
            ids = model.generate(**enc, do_sample=False, max_new_tokens=limit)[:,enc.input_ids.shape[1]:].tolist()
        elapsed = time.monotonic()-tick
        results = []
        for row, (_, refs) in zip(ids, requests, strict=True):
            text = proc.tokenizer.decode(row, skip_special_tokens=True)
            results.append(dict(ids=row, text=text))
        save(dest.with_suffix('.output.json'), dict(seconds=elapsed, results=results))
        return results

    for key, spec in cfg['streams'].items():
        tape = Path(cfg['source'])/'tapes'/key
        assert sha(tape) == spec['sha']
        folder = d/key
        folder.mkdir()
        segments = list(clips(tape))
        assert len(segments) == spec['n_segments']
        rows, groups = [], []
        for lo, hi in windows(len(segments)):
            while len(rows) < hi:
                pos = len(rows)
                refs = segments[pos:min(hi, pos+cfg['batch'])]
                batch = f'clip-{pos:04}'
                results = call(folder/batch, [(OBSERVE, r) for r in refs], 256)
                for j, (frames, item) in enumerate(zip(refs, results, strict=True)):
                    rows.append(dict(index=len(rows), frames=frames, call=batch, row=j,
                        available_after_segment=pos+len(refs)-1, parsed=decode(item['text'],len(frames)),
                        raw=item['text']))
                save(folder/f'{batch}.parsed.json', rows[pos:])
                status('writing', video=key, completed=len(rows), planned=len(segments))
            lines = [json.dumps([i, r['parsed'] or r['raw']],ensure_ascii=False)
                     for i,r in enumerate(rows[lo:hi])]
            batch = f'window-{lo:04}'
            result = call(folder/batch, [(GROUP+'\n'.join(lines), [])], 128)[0]
            groups.append(dict(span=[lo,hi], call=batch, parsed=decode(result['text'],hi-lo,grouping=True)))
            groups[-1]['cuts_after'] = reconcile(groups)
            save(folder/f'{batch}.parsed.json',groups[-1])
        save(folder/'sealed.json',dict(key=key, source=spec, segments=rows, windows=groups,
                                       cuts=reconcile(groups)))
    save(d/'seal.json',dict(seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                              streams={k:sha(d/k/'sealed.json') for k in cfg['keys']}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('--gpu',required=True,choices=['013'])
    args=ap.parse_args()
    d=args.out
    cfg=json.loads((d/'design.json').read_text())
    policy=dict(preference=list(args.gpu),minimum_free_mib=cfg['lease'],stable_observations=2)
    assert preferences(policy)==list('013')
    control=d/'control'
    control.mkdir()
    gpu=None
    def status(state, **kwargs):
        data=dict(at=datetime.now(ZoneInfo('Asia/Singapore')).isoformat(), state=state,
                  pid=os.getpid(), gpu=gpu, watched=preferences(policy), **kwargs)
        with (control/'history.jsonl').open('a') as f:
            print(json.dumps(data),file=f)
        save(control/'tmp.json',data)
        os.replace(control/'tmp.json',control/'queue_status.json')
    try:
        with acquire(policy,lambda info:status('waiting',admission=info)) as (gpu,_):
            assert gpu['index'] in list('013')
            os.environ['CUDA_VISIBLE_DEVICES']=gpu['uuid']
            status('loading')
            run(d,cfg,status)
        status('complete')
    except BaseException as exc:
        status('failed',error=repr(exc))
        raise


if __name__=='__main__':
    main()
