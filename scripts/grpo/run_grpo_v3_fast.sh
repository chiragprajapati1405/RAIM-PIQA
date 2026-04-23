#!/bin/bash

# ============================================
# GRPO Training - FAST Version (No CPU Offload)
# Optimized for V100S-32GB with sufficient headroom
# ============================================

# Memory Safety
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 

# Model Path (SFT pre-trained)
MODEL_PATH="/mnt/sdb1/Chirag/sft_final_model-merged"

# Data
DATA_PATH="data/1536/train_90.jsonl"
OUTPUT_DIR="output/qwen3_8b_grpo_v3_fast_AG"

swift rlhf \
    --rlhf_type grpo \
    --model $MODEL_PATH \
    --model_type qwen3_vl \
    --train_type lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --quant_method bnb \
    --quant_bits 8 \
    --num_generations 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    \
    --max_completion_length 1024 \
    --max_length 2560 \
    --model_kwargs '{"max_pixels": 1048576}' \
    \
    --reward_funcs base_acc format_reward naturalness preference_consistency \
    --reward_weights 2.0 1.0 0.5 1.0 \
    --external_plugins plugins/reward_funcs.py \
    \
    --dataset $DATA_PATH \
    --learning_rate 5e-6 \
    --temperature 0.7 \
    --beta 0.1 \
    --num_train_epochs 2 \
    --save_steps 10 \
    --save_total_limit 3 \
    --logging_steps 1 \
    --output_dir $OUTPUT_DIR \
    --log_completions true
