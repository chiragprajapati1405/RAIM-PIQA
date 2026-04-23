import os
import sys

# --- 1. MEMORY SAFETY & OPTIMIZATION (Matches evaluate_metrics.py) ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["IMAGE_MAX_TOKEN_NUM"] = "2240"  # Reduced for V100 SDPA compatibility

import json
import torch
import re
import glob
from swift.llm import PtEngine, RequestConfig, InferRequest
from tqdm import tqdm

# ================= CONFIGURATION =================
BASE_MODEL = "/mnt/sdb1/SFT_200_checkpoint-85-merged"
#ADAPTER_PATH = "/home/ovais/Documents/output/qwen3_8b_grpo_v12_fast/v1-20260223-120556/checkpoint-30"

IMAGES_DIR = "/home/ovais/Documents/eval_data_piqa/ForPhase2_Validation/images"
OUTPUT_FILE = "/home/ovais/Documents/eval_data_piqa/predictions.jsonl"

# ================= PROMPTS =================
SYSTEM_PROMPT = (
    "You are an expert in Image Quality Assessment (IQA). "
    "Compare the two images (Image A on the left, Image B on the right) provided. "
    "Analyze the differences in detail (texture, noise, sharpness, etc.) using the <thinking>...</thinking> format, "
    "and finally provide a conclusion in <answer>A/B</answer>."
)

USER_PROMPT_PREFIX = (
    "<image><image>\n"
    "Please compare the following image pairs. The first pair is the global view, followed by detailed crops.\n"
)

# ================= SETUP =================
#print(f"⏳ Loading GRPO Model from {ADAPTER_PATH}...")

engine = PtEngine(
    BASE_MODEL, 
    #adapters=[ADAPTER_PATH], 
    max_batch_size=1, 
    dtype=torch.float16,
    quant_method='bnb',
    quant_bits=8
)

# ================= COLLECT IMAGE PAIRS =================
def get_image_pairs():
    all_images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*_merged_c0.jpg")))
    pairs = []
    for c0_path in all_images:
        basename = os.path.basename(c0_path)
        match = re.match(r'([ps])_(\d+)_merged_c0\.jpg', basename)
        if match:
            sample_id = f"{match.group(1)}_{match.group(2)}"
            c1_path = c0_path.replace("_c0.jpg", "_c1.jpg")
            if os.path.exists(c1_path):
                pairs.append((sample_id, c0_path, c1_path))
    return pairs

# ================= MAIN INFERENCE =================
print("🔍 Collecting image pairs...")
image_pairs = get_image_pairs()
print(f"📸 Found {len(image_pairs)} image pairs")

results = []
req_config = RequestConfig(max_tokens=1024, temperature=0.1)

print("🚀 Running Inference...")

for i, (sample_id, c0_path, c1_path) in enumerate(tqdm(image_pairs)):
    images = [c0_path, c1_path]
    
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': USER_PROMPT_PREFIX}
    ]
    
    req = InferRequest(messages=messages, images=images)
    resp_obj = engine.infer([req], req_config)[0]
    pred_raw = resp_obj.choices[0].message.content
    
    results.append({
        "images": [f"./images/{sample_id}_merged_c0.jpg", f"./images/{sample_id}_merged_c1.jpg"],
        "solution": pred_raw
    })
    
    # Periodic Cleanup
    if i % 5 == 0:
        torch.cuda.empty_cache()

# ================= SAVE OUTPUT =================
print(f"\n💾 Saving predictions to {OUTPUT_FILE}...")
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    for result in results:
        f.write(json.dumps(result, ensure_ascii=False) + '\n')

print(f"✅ Done! Generated {len(results)} predictions")
print(f"\n📦 To create submission:")
print(f"   cd /home/ubuntu/chirag/eval_data_piqa")
print(f"   zip submission.zip predictions.jsonl")
