#!/usr/bin/env bash
# Single-GPU V5 integration regression. Run with an isolated local Ray session.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d "$PWD/replay.XXXXXXXX")
echo "Artifacts in $work"
cd "$work"
export USE_SWIFT_V5=1 VLLM_USE_V2_MODEL_RUNNER=1 REPLAY_TRACE="$work/trace.jsonl"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python "$here/prepare.py"
swift rl \
    --mode ray --backend hf --rlhf_type grpo \
    --model "$work/tiny" --model_type llama --template default \
    --tuner full --torch_dtype bfloat16 --attn_impl sdpa \
    --dataset "$work/prompts.jsonl" --orm replay_choice --external_plugins "$here/replay_reward.py" \
    --sampler_mode colocate --rollout_sampler vllm --vllm_gpu_memory_utilization 0.2 \
    --vllm_enforce_eager true --vllm_max_model_len 128 --vllm_max_num_seqs 8 \
    --enable_sampling_replay true --replay_json_schema '{"type":"integer","enum":[1,2]}' \
    --temperature 0.7 --top_k 16 --top_p 1.0 --beta 0 \
    --max_completion_length 8 --max_length 128 --generation_batch_size 1 --num_generations 8 \
    --per_device_train_batch_size 4 --gradient_accumulation_steps 2 \
    --max_steps 1 --logging_steps 1 --save_steps 1 --learning_rate 0.001 \
    --log_completions true --output_dir "$work/out" 2>&1 | tee train.log
python "$here/verify.py"
