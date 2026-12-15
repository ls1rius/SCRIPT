"""One-source CPU integration probe. Use only archived observations."""
import os
import sys
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
from script.run_qwen_memory import read, save, sha
from script_core.haven_tools import build_index


def local_model(cfg):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    torch.set_num_threads(10)
    proc = AutoProcessor.from_pretrained(cfg['model'],local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg['model'], local_files_only=True, dtype=torch.bfloat16, device_map='cpu',
        attn_implementation='sdpa').eval()
    return proc, model


def write(d):
    import time
    import torch
    spec = read(d/'design.json')
    cfg = read(Path(spec['run'])/'design.json')
    path = Path(spec['memory'])
    memory = read(path)
    save(d/'source.json',dict(source=sha(path),model=cfg['model']))
    proc, model = local_model(cfg)
    calls = []
    def generate(prompt):
        dest = d/f'summary-{len(calls)}'
        text = proc.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True)
        enc = proc(text=[text],return_tensors='pt')
        save(dest.with_suffix('.input.json'),dict(text=text,ids=enc.input_ids.tolist()))
        start = time.monotonic()
        with torch.inference_mode():
            ids = model.generate(**enc,do_sample=False,max_new_tokens=160)[0,enc.input_ids.shape[1]:].tolist()
        raw = proc.tokenizer.decode(ids,skip_special_tokens=True)
        save(dest.with_suffix('.output.json'),dict(ids=ids,raw=raw,seconds=time.monotonic()-start))
        calls.append(dest.name)
        print(dest.name,raw,flush=True)
        return raw
    save(d/'index.json',build_index(memory,generate))
    save(d/'index-seal.json',{p.name:sha(p) for p in d.glob('*.json')})


if __name__=='__main__':
    write(Path(sys.argv[1]))
