#!/bin/bash

# ============================================
# GRPO Training v10 - Balanced Data (200 samples)
# Flipped image augmentation for 50-50 A/B balance
# Binary rewards: accuracy (0/1) + consistency (0/1)
# Lower beta (0.01) to allow more policy shift from SFT
# ============================================

# Memory Safety
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Model Path (SFT pre-trained)
MODEL_PATH="/mnt/sdb1/Chirag_models/sft_final_model-merged"

# Data
DATA_PATH="data/1536/train_200_balanced.jsonl"
OUTPUT_DIR="output/qwen3_8b_grpo_v10_balanced_200_images"

swift rlhf \
    --rlhf_type grpo \
    --model $MODEL_PATH \
    --model_type qwen3_vl \
    --train_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    --quant_method bnb \
    --quant_bits 8 \
    --num_generations 8 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    \
    --max_completion_length 1024 \
    --max_length 2560 \
    --model_kwargs '{"max_pixels": 1048576}' \
    \
    --reward_funcs accuracy consistency \
    --reward_weights 1.0 0.5 \
    --external_plugins plugins/reward_funcs_v9.py \
    \
    --dataset $DATA_PATH \
    --learning_rate 1e-6 \
    --temperature 1.0 \
    --beta 0.01 \
    --num_train_epochs 1 \
    --save_steps 5 \
    --save_total_limit 3 \
    --logging_steps 1 \
    --output_dir $OUTPUT_DIR \
    --log_completions true \
    --resume_from_checkpoint "/home/ovais/Documents/output/qwen3_8b_grpo_v10_balanced_200_images/v0-20260215-120731/checkpoint-100"
