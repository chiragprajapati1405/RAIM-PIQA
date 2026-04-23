#!/bin/bash

# ================================================================
# GRPO v13 - Pure Accuracy Focus
# Uses SFT merged + SFT v2 adapter as base
# Goal: push accuracy from 60% → 90%
# ================================================================

# Memory Safety
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

# ==============================================================
# Using original SFT merged model + SFT v2 LoRA adapter
# ==============================================================

MODEL_PATH="/mnt/sdb1/Chirag_models/sft_final_model-merged"
ADAPTER_PATH="/home/ovais/Documents/output/qwen3_8b_sft_balanced_v2/v0-20260302-132716/checkpoint-50"

DATA_PATH="data/1536/train_200_balanced.jsonl"
OUTPUT_DIR="output/qwen3_8b_grpo_v13_debiased"

swift rlhf \
    --rlhf_type grpo \
    --model $MODEL_PATH \
    --adapters $ADAPTER_PATH \
    --model_type qwen3_vl \
    --train_type lora \
    --lora_rank 16 \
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
    --reward_funcs base_acc preference_consistency \
    --reward_weights 5.0 1.0 \
    --external_plugins plugins/reward_funcs.py plugins/eval_callback.py \
    \
    --dataset $DATA_PATH \
    --learning_rate 1e-5 \
    --temperature 0.9 \
    --beta 0.03 \
    --num_train_epochs 2 \
    --save_steps 10 \
    --save_total_limit 5 \
    --logging_steps 1 \
    --output_dir $OUTPUT_DIR \
    --log_completions true \
    --resume_from_checkpoint output/qwen3_8b_grpo_v13_debiased/v5-20260309-091406/checkpoint-100 \
    --resume_only_model true
