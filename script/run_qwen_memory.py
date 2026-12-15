"""Local Qwen memory writer. Run the frozen copy from the project root."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
from script.gpu_queue import acquire
from script.run_stream_probe import replay_packets, matched_frame
from script_core.qwen_hierarchy import OBSERVE, observation, segment_times, group_requests, hierarchy


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, ensure_ascii=False)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(d, manifest):
    for line in (d / manifest).read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if sha(d/name) != digest:
            raise ValueError(f"changed input {name}")


def load_model(cfg, low_memory=False, resident_layers=0):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    path = Path(cfg["model"]).resolve(strict=True)
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    proc.tokenizer.padding_side = "left"
    streamed = not low_memory and cfg.get('stream_vision',False)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cpu" if low_memory or streamed else {"": 0}).eval()
    if streamed:
        # Keep the autoregressive decoder resident. Only load each vision block
        # during image prefill. Embedding is an exact row lookup on the host.
        from accelerate import cpu_offload
        vision = model.model.visual
        language = model.model.language_model
        if model.lm_head.weight is language.embed_tokens.weight:
            raise ValueError("dedicated input embedding required")
        blocks, embedding, head = vision.blocks, language.embed_tokens, model.lm_head
        vision.blocks = torch.nn.ModuleList()
        language.embed_tokens = None
        model.lm_head = None
        model.to("cuda:0")
        vision.blocks, language.embed_tokens, model.lm_head = blocks, embedding, head
        # Prefill has the largest activation peak. Stage the untied output
        # projection once, after prefill, and keep it on device during decoding.
        host_weight = head.weight
        def lookup(_, args):
            if args[0].shape[-1] > 1:
                head.weight = host_weight
            return (args[0].cpu(),)

        def project(module, args):
            if module.weight.device != args[0].device:
                module.weight = torch.nn.Parameter(host_weight.to(args[0].device),requires_grad=False)

        embedding.register_forward_pre_hook(lookup)
        embedding.register_forward_hook(lambda _, args, out: out.to("cuda:0"))
        head.register_forward_pre_hook(project)
        for block in blocks:
            cpu_offload(block, execution_device=torch.device("cuda:0"))
    if low_memory:
        from accelerate import cpu_offload
        body = model.model.language_model
        layers = body.layers
        body.layers = torch.nn.ModuleList()
        model.to("cuda")
        body.layers = layers
        for i, layer in enumerate(layers):
            if i < resident_layers:
                layer.to("cuda:0")
            else:
                cpu_offload(layer, execution_device=torch.device("cuda:0"))
    return proc, model


def generate(proc, model, dest, prompts, frames, limit):
    import torch
    texts, images, refs = [], [], []
    for prompt, batch in zip(prompts, frames, strict=True):
        content = []
        hashes = []
        for t, ref in batch:
            im = matched_frame(ref)
            images.append(im)
            hashes.append([t, ref[1], ref[2], hashlib.sha256(im.tobytes()).hexdigest()])
            content.append(dict(type="image"))
        content.append(dict(type="text", text=prompt))
        texts.append(proc.apply_chat_template([dict(role="user", content=content)],
                                               tokenize=False, add_generation_prompt=True))
        refs.append(hashes)
    enc = proc(text=texts, images=images or None, padding=True, return_tensors="pt")
    save(dest.with_suffix(".input.json"), dict(texts=texts, frames=refs, limit=limit,
         ids=enc.input_ids.tolist(), masks=enc.attention_mask.tolist()))
    tick = time.monotonic()
    with torch.inference_mode():
        ids = model.generate(**enc.to("cuda"), do_sample=False,
                             max_new_tokens=limit)[:, enc.input_ids.shape[1]:].tolist()
    decoded = proc.tokenizer.batch_decode(ids, skip_special_tokens=True)
    save(dest.with_suffix(".output.json"), dict(ids=ids, texts=decoded,
         seconds=time.monotonic()-tick))
    return decoded


def write_bank(d, cfg, status, smoke):
    import torch
    start = time.monotonic()
    proc, model = load_model(cfg, smoke)
    save(d/"environment.json", dict(load=time.monotonic()-start, torch=torch.__version__,
         model=cfg["model"], smoke=smoke, dtype="bfloat16"))
    banks = read(d/"banks.json")
    receipts = {}
    for k, bank in banks.items():
        tape = Path(cfg["baseline"])/"7b/banks"/("stream_"+k)
        if sha(tape) != bank["tape_sha"]:
            raise ValueError(k)
        _, ts, refs = replay_packets(tape)
        lookup = dict(zip(ts, refs, strict=True))
        groups = segment_times(bank["20"])
        if smoke:
            groups = groups[:1]
        folder = d/k
        folder.mkdir(exist_ok=True)
        status("captions", video=k, completed=0, planned=len(groups))
        clips = []
        for pos in range(0, len(groups), cfg["batch"]):
            batch = groups[pos:pos+cfg["batch"]]
            dest = folder/f"clip-{pos:04}"
            # Only resume whole batches with matching frozen input and output.
            receipt = dest.with_suffix(".receipt.json")
            if receipt.exists():
                verify_batch(dest)
                texts = read(dest.with_suffix(".output.json"))["texts"]
            else:
                frames = [[(t, lookup[t]) for t in group] for group in batch]
                texts = generate(proc, model, dest, [OBSERVE]*len(batch), frames, cfg["clip_tokens"])
                save(receipt, hashes(dest))
            for j, (times, raw) in enumerate(zip(batch, texts, strict=True)):
                clips.append(dict(times=times, raw=raw, call=dest.name, row=j,
                                  **observation(raw)))
            status("captions", video=k, completed=len(clips), planned=len(groups))
        status("grouping", video=k, clips=len(clips))
        outputs = []
        for (lo, hi), prompt in group_requests(clips):
            # A singleton has exactly one possible partition; no model call.
            if hi-lo == 1:
                outputs.append('{"starts":[0]}')
                continue
            dest = folder/f"scene-{lo:04}"
            if dest.with_suffix(".receipt.json").exists():
                verify_batch(dest)
                text, = read(dest.with_suffix(".output.json"))["texts"]
            else:
                text, = generate(proc, model, dest, [prompt], [[]], cfg["scene_tokens"])
                save(dest.with_suffix(".receipt.json"), hashes(dest))
            outputs.append(text)
        result = hierarchy(clips, outputs)
        target = folder/"sealed.json"
        if target.exists():
            assert read(target) == result
        else:
            save(target, result)
        receipts[k] = sha(target)
        status("sealed", video=k, videos=len(receipts), scenes=len(result["scenes"]))
        if smoke:
            break
    save(d/"seal.json", dict(streams=receipts, seconds=time.monotonic()-start,
                             peak_mib=torch.cuda.max_memory_allocated()//2**20))


def hashes(dest):
    return {ext: sha(dest.with_suffix("."+ext+".json")) for ext in ("input", "output")}


def verify_batch(dest):
    if read(dest.with_suffix(".receipt.json")) != hashes(dest):
        raise ValueError(f"corrupt batch {dest}")


def leased(out, gpu_ids, lease, job):
    control = out/"control"
    control.mkdir()
    gpu = None

    def status(state, **kwargs):
        data = dict(at=time.strftime("%F %T"), pid=os.getpid(), gpu=gpu,
                    state=state, **kwargs)
        with (control/"history.jsonl").open("a") as f:
            print(json.dumps(data), file=f)
        save(control/"tmp.json", data)
        os.replace(control/"tmp.json", control/"queue_status.json")

    try:
        policy = dict(preference=list(gpu_ids), minimum_free_mib=lease, stable_observations=2)
        with acquire(policy, lambda info: status("waiting", admission=info)) as (gpu, _):
            assert gpu["index"] in gpu_ids
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
            import torch
            assert torch.cuda.device_count() == 1
            torch.cuda.set_per_process_memory_fraction(
                (lease-960)*2**20/torch.cuda.get_device_properties(0).total_memory)
            status("loading")
            job(status)
        status("complete")
    except BaseException as exc:
        status("failed", error=repr(exc))
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--gpu", choices=["01"], required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    d = args.out
    verify(d, "writer.sha")
    cfg = read(d/"design.json")
    if args.smoke != cfg["smoke"]:
        raise ValueError("wrong execution mode")
    leased(d, args.gpu, 6912 if args.smoke else cfg["lease_mib"],
           lambda status: write_bank(d, cfg, status, args.smoke))


if __name__ == "__main__":
    main()
