#!/bin/bash

# ================================================================
# GRPO v12 - SPEED OPTIMIZED for quick results
# All optimizations applied: fewer generations, 1 epoch,
# ZeRO Stage 2 (no param offload), smaller grad accumulation
# Estimated: ~1-1.5 days instead of 7.5 days
# ================================================================

# Memory Safety
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

# SFT balanced model (checkpoint-105 merged)
MODEL_PATH="/mnt/sdb1/SFT_200_checkpoint-85-merged"

DATA_PATH="data/1536/train_200_balanced.jsonl"
OUTPUT_DIR="output/qwen3_8b_grpo_v12_fast"

swift rlhf \
    --rlhf_type grpo \
    --model $MODEL_PATH \
    --train_type lora \
    --model_type qwen3_vl \
    \
    --deepspeed ds_config_z2.json \
    --quant_method bnb \
    --quant_bits 8 \
    --num_generations 4 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    \
    --max_completion_length 1024 \
    --max_length 2560 \
    --model_kwargs '{"max_pixels": 1100000}' \
    \
    --reward_funcs base_acc expert_vocab comparative_logic no_fluff preference_consistency \
    --reward_weights 1.0 0.5 0.5 1.0 0.5 \
    --external_plugins plugins/reward_funcs.py \
    \
    --dataset $DATA_PATH \
    --learning_rate 2e-6 \
    --temperature 0.9 \
    --beta 0.01 \
    --num_train_epochs 1 \
    --save_steps 10 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --output_dir $OUTPUT_DIR \
    --log_completions true
