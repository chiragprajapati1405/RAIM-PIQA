import os
import sys

# 1. Force Memory Safety
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"

# 2. Import the correct arguments class
from swift.llm.train.sft import sft_main, TrainArguments
import swift.llm

# --- VISION PATCH ---
print("🔧 Applying Vision Blindness Patch...")
original_loader = swift.llm.get_model_tokenizer

def force_vision_loader(*args, **kwargs):
    print("\n>>> 🚀 INJECTING 'all-linear' (Vision + Language) 🚀 <<<")
    kwargs['lora_target_modules'] = ['all-linear']
    return original_loader(*args, **kwargs)

swift.llm.get_model_tokenizer = force_vision_loader
# --------------------

# --- CONFIGURATION ---
print("🚀 Starting Small Batch SFT...")

args = TrainArguments(
    model='model_weights/Qwen3-VL-8B-Instruct',
    
    # Data Split (90 Train / 10 Val)
    dataset=['data/1536/train_sft_90.jsonl'],
    val_dataset=['data/1536/test_sft_10.jsonl'],
    
    output_dir='output/qwen3_8b_sft_100_entries',
    
    # LoRA
    train_type='lora',
    lora_rank=8,
    lora_alpha=16,
    
    # Memory
    quant_method='bnb',
    quant_bits=8,
    gradient_checkpointing=True,
    
    # --- SMALL DATA ADJUSTMENTS ---
    num_train_epochs=5,             
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,  
    learning_rate=1e-4,             
    
    # --- FIX: Removed 'evaluation_strategy' ---
    do_eval=True,                   # Force evaluation
    eval_steps=10,                  # Check Val every 10 steps
    save_steps=10,                  # Save every 10 steps
    save_total_limit=2,
    logging_steps=1,
    
    # Stability
    max_length=4096,
    model_kwargs={'max_pixels': 1806336}
)

if __name__ == "__main__":
    sft_main(args)