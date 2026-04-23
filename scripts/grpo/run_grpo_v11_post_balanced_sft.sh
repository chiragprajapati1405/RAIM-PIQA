#!/bin/bash

# ================================================================
# GRPO v11 - Post Balanced SFT
# Uses the balanced-SFT model as base
# 4 rewards: accuracy, expert_vocab, comparative_logic, no_fluff
# Format reward REMOVED (always 0.5, wasting a reward slot)
# ================================================================

# Memory Safety
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1

# 1. Point to the NEW SFT model (balanced, after merge)
# IMPORTANT: After run_sft_balanced.py finishes, merge the LoRA first:
#   swift export --model /mnt/sdb1/Chirag/sft_final_model-merged \
#     --adapters output/qwen3_8b_sft_balanced_200/<version>/checkpoint-<best> \
#     --output_dir /mnt/sdb1/Chirag_models/sft_balanced_merged
# Then set MODEL_PATH below to the merged model path.
MODEL_PATH="/mnt/sdb1/SFT_200_checkpoint-105-merged"

DATA_PATH="data/1536/train_200_balanced.jsonl"
OUTPUT_DIR="output/qwen3_8b_grpo_v11_post_balanced_sft"

swift rlhf \
    --rlhf_type grpo \
    --model $MODEL_PATH \
    --train_type lora \
    --model_type qwen3_vl \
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
    --num_train_epochs 2 \
    --save_steps 5 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --output_dir $OUTPUT_DIR \
    --log_completions true
