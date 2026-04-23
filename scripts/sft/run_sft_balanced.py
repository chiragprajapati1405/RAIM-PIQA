import os
import sys

# 1. Force Memory Safety
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"

# 2. Import the correct arguments class
from swift.llm.train.sft import sft_main, TrainArguments
import swift.llm

# --- VISION PATCH ---
# Forces LoRA to train both vision encoder + language model
print("🔧 Applying Vision Blindness Patch...")
original_loader = swift.llm.get_model_tokenizer

def force_vision_loader(*args, **kwargs):
    print("\n>>> 🚀 INJECTING 'all-linear' (Vision + Language) 🚀 <<<")
    kwargs['lora_target_modules'] = ['all-linear']
    return original_loader(*args, **kwargs)

swift.llm.get_model_tokenizer = force_vision_loader
# --------------------

# --- CONFIGURATION ---
# Strategy: Gentle rebalancing SFT to fix A-bias (84% A → ~50% A)
# Using the EXISTING SFT model as base (not raw Qwen3-VL)
# KEY FIX: Lower LR (2e-5 not 1e-4) + fewer epochs (3 not 5)
# Epoch 1-2 → 75% A (Score=0.4604, ACC=60.8%). Epoch 3 should reduce A-bias further.
print("🚀 Resuming Balanced SFT v2 from checkpoint-50 for 1 more epoch...")

args = TrainArguments(
    # Use the MERGED SFT model as starting point
    # This retrains on balanced data to fix A-bias
    model='/mnt/sdb1/Chirag_models/sft_final_model-merged',

    # Data: balanced 200 samples (100A + 100B, includes flipped images)
    dataset=['data/1536/train_200_balanced_sft.jsonl'],

    output_dir='output/qwen3_8b_sft_balanced_v2',

    # LoRA (same settings as original SFT)
    train_type='lora',
    lora_rank=16,
    lora_alpha=32,

    # Memory
    quant_method='bnb',
    quant_bits=8,
    gradient_checkpointing=True,

    # DeepSpeed CPU offload to fit 30 lac pixels
    # deepspeed='ds_config_sft.json',

    # --- TRAINING: 3 epochs total, resuming from checkpoint-50 ---
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,          # Gentle LR — previous 1e-4 overcorrected to B-bias

    # Logging & Saving (save often to pick best checkpoint)
    save_steps=5,
    save_total_limit=5,
    logging_steps=1,

    # Stability
    max_length=7168,
    model_kwargs={'max_pixels': 1802000},  # 30 lac — 0.92x scale, with CPU offload

    # Resume from checkpoint-50 (end of epoch 2)
    resume_from_checkpoint='/home/ovais/Documents/output/qwen3_8b_sft_balanced_v2/v1-20260303-121036/checkpoint-55'
)

if __name__ == "__main__":
    sft_main(args)
