"""
GRPO Checkpoint Evaluator
Run this AFTER training starts. It monitors for new checkpoints
and evaluates accuracy on 10 test samples.

Usage:
  conda activate raim_env
  python eval_checkpoint.py <checkpoint_path>

Example:
  python eval_checkpoint.py output/qwen3_8b_grpo_v13_debiased/v0-xxxx/checkpoint-5
"""
import os
import sys
import json
import re

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["IMAGE_MAX_TOKEN_NUM"] = "2240"
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from swift.llm import PtEngine, RequestConfig, InferRequest

# ============ CONFIG ============
BASE_MODEL = "/mnt/sdb1/Chirag_models/sft_final_model-merged"
SFT_ADAPTER = "/home/ovais/Documents/output/qwen3_8b_sft_balanced_v2/v0-20260302-132716/checkpoint-50"
TEST_FILE = "data/1536/test_10.jsonl"
IMAGES_BASE = "data/1536/images"

SYSTEM_PROMPT = (
    "You are an expert in Image Quality Assessment (IQA). "
    "Compare the two images (Image A on the left, Image B on the right) provided. "
    "Analyze the differences in detail (texture, noise, sharpness, etc.) using the <thinking>...</thinking> format, "
    "and finally provide a conclusion in <answer>A/B</answer>."
)

def evaluate(checkpoint_path=None):
    print(f"\n{'='*60}")
    print(f"Evaluating checkpoint: {checkpoint_path or 'SFT only'}")
    print(f"{'='*60}")
    
    # Load model with adapters
    adapters = [SFT_ADAPTER]
    if checkpoint_path:
        adapters.append(checkpoint_path)
    
    engine = PtEngine(
        BASE_MODEL,
        adapters=adapters,
        max_batch_size=1,
        dtype=torch.float16,
        quant_method='bnb',
        quant_bits=8
    )
    
    # Load test data
    test_samples = []
    with open(TEST_FILE) as f:
        for line in f:
            test_samples.append(json.loads(line))
    
    req_config = RequestConfig(max_tokens=512, temperature=0.1)
    correct = 0
    total = 0
    
    for sample in test_samples:
        # Get ground truth
        gt_match = re.search(r'<answer>\s*([AB])\s*</answer>', sample.get('solution', ''), re.IGNORECASE)
        if not gt_match:
            continue
        gt = gt_match.group(1).upper()
        
        # Build image paths
        images = [os.path.join(IMAGES_BASE, os.path.basename(img)) if not os.path.isabs(img) else img for img in sample['images']]
        
        # Run inference
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': '<image><image>\nPlease compare the following image pairs. The first pair is the global view, followed by detailed crops.'}
        ]
        
        req = InferRequest(messages=messages, images=images)
        resp = engine.infer([req], req_config)[0]
        pred_text = resp.choices[0].message.content
        
        pred_match = re.search(r'<answer>\s*([AB])\s*</answer>', pred_text, re.IGNORECASE)
        pred = pred_match.group(1).upper() if pred_match else '?'
        
        is_correct = pred == gt
        correct += int(is_correct)
        total += 1
        
        mark = '✅' if is_correct else '❌'
        print(f"  {mark} GT={gt} Pred={pred} | {os.path.basename(images[0])}")
        
        torch.cuda.empty_cache()
    
    acc = 100 * correct / total if total > 0 else 0
    print(f"\n📊 Accuracy: {correct}/{total} = {acc:.0f}%")
    print(f"{'='*60}\n")
    
    # Cleanup
    del engine
    torch.cuda.empty_cache()
    
    return acc

if __name__ == "__main__":
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else None
    evaluate(checkpoint)
