#!/bin/bash

# 1. Set Memory Safety
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 

# 2. Generate the Python Driver Script
cat << 'EOF' > sft_driver_final.py
import os
import sys

# --- ROBUST IMPORTS (The Fix) ---
try:
    # Try the standard location
    from swift.llm import sft_main, SftArguments
except ImportError:
    try:
        # Try the submodule location (likely for your version)
        from swift.llm.sft import sft_main, SftArguments
    except ImportError:
        # Try the internal training location
        from swift.llm.train.sft import sft_main, SftArguments

import swift.llm.utils.model as model_utils

# --- MONKEY PATCH: FORCE VISION TRAINING ---
print("Applying 'all-linear' Patch to SFT...")

# Save the original loader
original_loader = swift.llm.get_model_tokenizer

# Create our wrapper
def force_vision_loader(*args, **kwargs):
    print("\n>>> 🚀 INJECTING 'all-linear' (Vision + Language) 🚀 <<<")
    # This forces the model to train Vision + Language adapters
    kwargs['lora_target_modules'] = ['all-linear']
    return original_loader(*args, **kwargs)

# Overwrite the library function
swift.llm.get_model_tokenizer = force_vision_loader
# -------------------------------------------

# --- CONFIGURATION ---
args = SftArguments(
    model='model_weights/Qwen3-VL-8B-Instruct',
    dataset=['data/1536/train_90.jsonl'],
    output_dir='output/qwen3_8b_sft_final',
    
    # LoRA Settings
    train_type='lora',
    lora_rank=8,
    lora_alpha=16,
    
    # Memory Settings
    quant_method='bnb',
    quant_bits=8,
    gradient_checkpointing=True,
    
    # Training Loop
    num_train_epochs=3,             # 3 Epochs
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,             # High LR for SFT
    
    # Stability
    max_length=2048,
    model_kwargs={'max_pixels': 1048576}, # 1MP Resolution
    
    # Logging
    save_steps=50,
    save_total_limit=2,
    logging_steps=1
)

if __name__ == "__main__":
    print("Starting SFT Training...")
    sft_main(args)
EOF

# 3. Make Executable and Run
echo "Running SFT Driver..."
python sft_driver_final.py