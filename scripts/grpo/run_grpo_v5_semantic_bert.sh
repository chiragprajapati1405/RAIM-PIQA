#!/bin/bash

# ============================================
# GRPO Training v5 - With BERT Semantic Similarity
# Optimized for accuracy and reasoning quality
# ============================================

# Memory Safety
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Note: HF_HUB_OFFLINE removed - BERT needs to download for semantic_similarity reward

# Model Path (SFT pre-trained)
MODEL_PATH="/mnt/sdb1/Chirag_models/sft_final_model-merged"

# Data
DATA_PATH="data/1536/train_90.jsonl"
OUTPUT_DIR="output/qwen3_8b_grpo_v5_semantic_bert"

swift rlhf \
    --rlhf_type grpo \
    --model $MODEL_PATH \
    --model_type qwen3_vl \
    --train_type lora \
    --lora_rank 8 \
    --lora_alpha 32 \
    \
    --deepspeed ds_config.json \
    --quant_method bnb \
    --quant_bits 8 \
    --num_generations 4 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --gradient_checkpointing true \
    \
    --max_completion_length 1024 \
    --max_length 2560 \
    --model_kwargs '{"max_pixels": 1048576}' \
    \
    --reward_funcs base_acc format_reward preference_consistency semantic_similarity no_fluff naturalness \
    --reward_weights 3.0 1.0 1.5 2.0 0.5 0.5 \
    --external_plugins plugins/reward_funcs.py \
    \
    --dataset $DATA_PATH \
    --learning_rate 1e-6 \
    --temperature 0.9 \
    --beta 0.03 \
    --num_train_epochs 3 \
    --save_steps 5 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --output_dir $OUTPUT_DIR \
    --log_completions true \
    --resume_from_checkpoint /home/ovais/Documents/output/qwen3_8b_grpo_v5_semantic_bert/v6-20260211-091530/checkpoint-105
