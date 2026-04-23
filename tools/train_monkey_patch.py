import os
# Force Memory Safety
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"

# 1. Import the library normally
import swift.llm 

# --- THE MONKEY PATCH (Simplified) ---
print("Applying Vision Patch to swift.llm...")

# Save the original loader function
original_loader = swift.llm.get_model_tokenizer

# Create our wrapper that forces 'all-linear'
def force_vision_loader(*args, **kwargs):
    print("\n\n>>> 🚀 INJECTING 'all-linear' TO FIX BLINDNESS 🚀 <<<")
    # This is the magic line that fixes the hallucination
    kwargs['lora_target_modules'] = ['all-linear']
    return original_loader(*args, **kwargs)

# Overwrite the library's function with ours
swift.llm.get_model_tokenizer = force_vision_loader
# -------------------------------------

# 2. Now import the runner (It will use our patched function)
from swift.llm import rlhf_main, RLHFArguments

# --- CONFIGURATION ---
# Note: We do NOT pass 'lora_target_modules' here (to avoid the crash).
# Our patch above handles it secretly.
args = RLHFArguments(
    rlhf_type='grpo',
    model='model_weights/Qwen3-VL-8B-Instruct',
    dataset=['data/1536/train_90.jsonl'],
    output_dir='output/qwen3_8b_grpo_patched_final',
    
    # LoRA
    train_type='lora',
    lora_rank=8,
    lora_alpha=16,
    
    # Memory
    quant_method='bnb',
    quant_bits=8,
    gradient_checkpointing=True,
    
    # Training
    num_generations=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=5e-6,  # Low LR
    num_train_epochs=1,
    save_steps=5,
    save_total_limit=2,
    logging_steps=1,
    
    # Stability
    max_completion_length=1024,
    max_length=3072, 
    model_kwargs={'max_pixels': 1048576},
    
    # Rewards
    reward_funcs=['base_acc', 'format_acc'],
    reward_weights=[1.0, 1.0],
    external_plugins=['plugins/reward_funcs.py'],
    
    # Safety
    beta=0.1
)

# --- START TRAINING ---
if __name__ == "__main__":
    print("Starting Training with Vision Patch...")
    rlhf_main(args)