#!/usr/bin/env bash
# Run once from the project root with a new experiment directory.
set -euo pipefail
out=${1:?new run directory}
p=/mnt/ssd2/hli/work/miniconda3/envs/vts/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=''
"$p" -m script.freeze_qwen_memory "$out"
exec >>"$out/pipeline.log" 2>&1
trap 'echo "failed $stage $(date -Is)" >> "$out/stages.log"' ERR
stage=writer
echo "$stage $(date -Is)" >> "$out/stages.log"
"$p" -u "$out/runtime/script/run_qwen_memory.py" "$out" --gpu 01
for stage in prepare answer score; do
    echo "$stage $(date -Is)" >> "$out/stages.log"
    "$p" -u "$out/runtime/script/run_qwen_comparison.py" "$out" "$stage" --gpu 01
done
echo "complete $(date -Is)" >> "$out/stages.log"
