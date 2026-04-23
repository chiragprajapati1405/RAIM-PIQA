import os
import sys

# --- MEMORY SAFETY & OPTIMIZATION ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["IMAGE_MAX_TOKEN_NUM"] = "2240"
os.environ["MAX_PIXELS"] = "1800000"  # Each tile is ~1.7M, fits fine

import json
import torch
import re
import glob
from PIL import Image
from swift.llm import PtEngine, RequestConfig, InferRequest
from tqdm import tqdm
from collections import Counter

# ================= CONFIGURATION =================
BASE_MODEL = "/mnt/sdb1/sft_final_model-merged"
ADAPTER_PATH = "/home/ovais/Documents/output/qwen3_8b_grpo_v5_semantic_bert/v5-20260207-230051/checkpoint-85"
NUM_VOTES = 3

IMAGES_DIR = "/home/ovais/Documents/eval_data_piqa/ForPhase2_Validation/images"
TILE_DIR = "/tmp/piqa_tiles"
OUTPUT_FILE = "/home/ovais/Documents/eval_data_piqa/predictions.jsonl"

# ================= PROMPTS =================
SYSTEM_PROMPT = (
    "You are an expert in Image Quality Assessment (IQA). "
    "You will see 4 images: Image A global view, Image A face crop, Image B global view, Image B face crop. "
    "Carefully analyze differences in detail (texture, noise, sharpness, color accuracy, artifact visibility) "
    "using the <thinking>...</thinking> format. "
    "Pay close attention to the face crops for fine detail comparison. "
    "Finally provide a conclusion in <answer>A/B</answer>."
)

USER_PROMPT_PREFIX = (
    "<image><image><image><image>\n"
    "Above are 4 high-resolution views:\n"
    "1. Image A - Global view\n"
    "2. Image A - Face/detail crop\n"
    "3. Image B - Global view\n"
    "4. Image B - Face/detail crop\n\n"
    "Compare these images carefully and determine which has better perceptual quality.\n"
)

# ================= TILE SPLITTING =================
os.makedirs(TILE_DIR, exist_ok=True)

def split_merged_image(merged_path, sample_id, suffix):
    """Split a merged image (global + crop side by side) into two tiles."""
    img = Image.open(merged_path)
    w, h = img.size
    mid = w // 2
    
    # Left half = global view, Right half = face/detail crop
    global_view = img.crop((0, 0, mid, h))
    face_crop = img.crop((mid, 0, w, h))
    
    global_path = os.path.join(TILE_DIR, f"{sample_id}_{suffix}_global.jpg")
    crop_path = os.path.join(TILE_DIR, f"{sample_id}_{suffix}_crop.jpg")
    
    global_view.save(global_path, quality=95)
    face_crop.save(crop_path, quality=95)
    
    return global_path, crop_path

# ================= SETUP =================
print(f"⏳ Loading model: {BASE_MODEL}")
print(f"   Adapter: {ADAPTER_PATH}")

engine = PtEngine(
    BASE_MODEL,
    adapters=[ADAPTER_PATH],
    max_batch_size=1, 
    dtype=torch.float16,
    device_map='auto',
    max_memory={0: '31GiB', 'cpu': '60GiB'},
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

# Pre-split all images into tiles
print("✂️  Splitting merged images into tiles...")
tile_data = {}
for sample_id, c0_path, c1_path in tqdm(image_pairs, desc="Splitting"):
    a_global, a_crop = split_merged_image(c0_path, sample_id, "A")
    b_global, b_crop = split_merged_image(c1_path, sample_id, "B")
    tile_data[sample_id] = (a_global, a_crop, b_global, b_crop)

print(f"🚀 Running Multi-Tile Inference with {NUM_VOTES}x majority voting...")

results = []

for i, (sample_id, c0_path, c1_path) in enumerate(tqdm(image_pairs)):
    a_global, a_crop, b_global, b_crop = tile_data[sample_id]
    
    # Send 4 separate hi-res tiles instead of 2 downscaled merged images
    images = [a_global, a_crop, b_global, b_crop]
    
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': USER_PROMPT_PREFIX}
    ]
    
    req = InferRequest(messages=messages, images=images)
    
    # Majority voting
    votes = []
    best_response = None
    for v in range(NUM_VOTES):
        temp = 0.1 if v == 0 else 0.3
        req_config = RequestConfig(max_tokens=1024, temperature=temp)
        resp_obj = engine.infer([req], req_config)[0]
        pred_raw = resp_obj.choices[0].message.content
        
        m = re.search(r'<answer>\s*([AB])\s*</answer>', pred_raw, re.IGNORECASE)
        if m:
            votes.append(m.group(1).upper())
            if best_response is None:
                best_response = pred_raw
        
        torch.cuda.empty_cache()
    
    # Use majority vote
    if votes:
        majority_answer = Counter(votes).most_common(1)[0][0]
        first_match = re.search(r'<answer>\s*([AB])\s*</answer>', best_response, re.IGNORECASE)
        if first_match and first_match.group(1).upper() != majority_answer:
            best_response = re.sub(
                r'<answer>\s*[AB]\s*</answer>', 
                f'<answer>{majority_answer}</answer>', 
                best_response, 
                flags=re.IGNORECASE
            )
        final_response = best_response
    else:
        final_response = best_response or pred_raw
    
    results.append({
        "images": [f"./images/{sample_id}_merged_c0.jpg", f"./images/{sample_id}_merged_c1.jpg"],
        "solution": final_response
    })
    
    if (i + 1) % 10 == 0:
        a_count = sum(1 for r in results if re.search(r'<answer>\s*A\s*</answer>', r.get('solution',''), re.IGNORECASE))
        print(f"  Progress: {i+1}/{len(image_pairs)} | A:{a_count} B:{i+1-a_count}")

# ================= SAVE OUTPUT =================
print(f"\n💾 Saving predictions to {OUTPUT_FILE}...")
with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    for result in results:
        f.write(json.dumps(result, ensure_ascii=False) + '\n')

a_total = sum(1 for r in results if re.search(r'<answer>\s*A\s*</answer>', r.get('solution',''), re.IGNORECASE))
print(f"✅ Done! {len(results)} predictions (A:{a_total}, B:{len(results)-a_total})")
print(f"\n📦 To create submission:")
print(f"   cd /home/ovais/Documents/eval_data_piqa")
print(f"   zip submission.zip predictions.jsonl")
