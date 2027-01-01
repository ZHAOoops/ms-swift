#!/usr/bin/env bash
# One-GPU smoke test. Install Twinkle with modelscope/twinkle#562 and vLLM 0.33.0 on every Ray node first.
# The schema restricts output to a JSON number. top_k is a second, explicit filter.
set -eu
export USE_SWIFT_V5=1
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" swift rl \
    --mode ray --backend hf --rlhf_type grpo \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --dataset 'AI-MO/NuminaMath-TIR#64' --orm accuracy \
    --system 'Respond with the final answer as a single JSON number.' \
    --sampler_mode colocate --rollout_sampler vllm \
    --vllm_gpu_memory_utilization 0.5 \
    --enable_sampling_replay true --replay_json_schema '{"type":"number"}' \
    --temperature 0.8 --top_k 32 --top_p 1.0 --beta 0 \
    --max_completion_length 64 --max_length 2048 \
    --num_generations 4 --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 --max_steps 2 --logging_steps 1 \
    --log_completions true --output_dir output/json-replay
