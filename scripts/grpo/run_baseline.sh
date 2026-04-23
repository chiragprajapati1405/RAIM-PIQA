# #!/bin/bash

# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# export HF_HUB_OFFLINE=1 

# MODEL_PATH="model_weights/Qwen3-VL-8B-Instruct"
# DATA_PATH="data/1536/train_90.jsonl"
# OUTPUT_DIR="output/qwen3_8b_grpo"

# swift rlhf \
#     --rlhf_type grpo \
#     --model $MODEL_PATH \
#     --train_type lora \
#     --lora_rank 8 \
#     --lora_alpha 16 \
#     \
#     --num_generations 2 \
#     --per_device_train_batch_size 1 \
#     --gradient_accumulation_steps 8 \
#     --gradient_checkpointing true \
#     --max_completion_length 512 \
#     --max_length 1024 \
#     \
#     --reward_funcs base_acc format_acc \
#     --reward_weights 1.0 1.0 \
#     --external_plugins plugins/reward_funcs.py \
#     \
#     --dataset $DATA_PATH \
#     --learning_rate 1e-5 \
#     --num_train_epochs 1 \
#     --save_steps 50 \
#     --save_total_limit 1 \
#     --logging_steps 1 \
#     --output_dir $OUTPUT_DIR


# v16

# #!/bin/bash

# # 1. Memory Safety
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# export HF_HUB_OFFLINE=1 

# MODEL_PATH="model_weights/Qwen3-VL-8B-Instruct"
# DATA_PATH="data/1536/train_90.jsonl"
# OUTPUT_DIR="output/qwen3_8b_grpo"

# # 2. Launch 8-BIT Training
# swift rlhf \
#     --rlhf_type grpo \
#     --model $MODEL_PATH \
#     --train_type lora \
#     --lora_rank 8 \
#     --lora_alpha 16 \
#     \
#     --quant_method bnb \
#     --quant_bits 8 \
#     \
#     --num_generations 2 \
#     --per_device_train_batch_size 1 \
#     --gradient_accumulation_steps 8 \
#     --gradient_checkpointing true \
#     \
#     --max_completion_length 1024 \
#     --max_length 2560 \
#     --model_kwargs '{"max_pixels": 1048576}' \
#     \
#     --reward_funcs base_acc format_acc \
#     --reward_weights 1.0 1.0 \
#     --external_plugins plugins/reward_funcs.py \
#     \
#     --dataset $DATA_PATH \
#     --learning_rate 1e-5 \
#     --num_train_epochs 1 \
#     --save_steps 5 \
#     --save_total_limit 1 \
#     --logging_steps 1 \
#     --output_dir $OUTPUT_DIR

#!/bin/bash

# Memory Safety
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 

# 1. Point to the REAL Base Model (The "Body")
MODEL_PATH="/mnt/sdb1/Chirag/sft_final_model-merged"

DATA_PATH="data/1536/train_90.jsonl"
OUTPUT_DIR="output/qwen3_8b_grpo_after_sft_5_rewardsF"

#RESUME_PATH="/home/ovais/Documents/output/qwen3_8b_grpo_after_sft_5_rewardsF/v15-20260204-015328/checkpoint-35"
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
    --model_kwargs '{"max_pixels": 1048576}' \
    \
    --reward_funcs base_acc format_reward expert_vocab comparative_logic no_fluff \
    --reward_weights 1.0 1.0 0.5 0.5 1.0 \
    --external_plugins plugins/reward_funcs.py \
    \
    --dataset $DATA_PATH \
    --learning_rate 2e-6 \
    --temperature 0.9 \
    --beta 0.04 \
    --num_train_epochs 1 \
    --save_steps 5 \
    --save_total_limit 2 \
    --logging_steps 1 \
    --output_dir $OUTPUT_DIR \
    --log_completions true