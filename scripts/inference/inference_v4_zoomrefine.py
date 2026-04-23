import os
import sys

# --- MEMORY SAFETY & OPTIMIZATION ---
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["IMAGE_MAX_TOKEN_NUM"] = "2240"
os.environ["MAX_PIXELS"] = "1800000"  # 18 lac - fits per-tile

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

IMAGES_DIR = "/home/ovais/Documents/eval_data_piqa/ForPhase2_Validation/images"
CROP_DIR = "/tmp/piqa_zoom_crops"
OUTPUT_FILE = "/home/ovais/Documents/eval_data_piqa/predictions.jsonl"

# ================= PROMPTS =================

# Step 1: Standard analysis with downscaled images (same as training)
SYSTEM_PROMPT_STEP1 = (
    "You are an expert in Image Quality Assessment (IQA). "
    "Compare the two images (Image A on the left, Image B on the right) provided. "
    "Analyze the differences in detail (texture, noise, sharpness, etc.) using the <thinking>...</thinking> format, "
    "and finally provide a conclusion in <answer>A/B</answer>."
)

USER_PROMPT_STEP1 = (
    "<image><image>\n"
    "Please compare the following image pairs. The first pair is the global view, followed by detailed crops.\n"
)

# Step 2: Refinement prompts per crop region
SYSTEM_PROMPT_REFINE = (
    "You are an expert in Image Quality Assessment (IQA). "
    "Compare the two images (Image A on the left, Image B on the right) provided. "
    "These are ZOOMED-IN crops at full resolution from a specific region. "
    "Analyze fine details carefully using the <thinking>...</thinking> format, "
    "and finally provide a conclusion in <answer>A/B</answer>."
)

CROP_PROMPTS = {
    "detail": (
        "<image><image>\n"
        "These are the DETAIL/FACE CROPS from Image A (left) and Image B (right) at full resolution.\n"
        "Previous global analysis: {context}\n\n"
        "Focus on: skin texture, hair strands, pore detail, fine edge definition.\n"
        "Provide your analysis and answer.\n"
    ),
    "center": (
        "<image><image>\n"
        "These are CENTER REGION CROPS from Image A (left) and Image B (right) at full resolution.\n"
        "Previous global analysis: {context}\n\n"
        "Focus on: overall sharpness, noise patterns, color transitions, dynamic range.\n"
        "Provide your analysis and answer.\n"
    ),
    "top": (
        "<image><image>\n"
        "These are TOP REGION CROPS from Image A (left) and Image B (right) at full resolution.\n"
        "Previous global analysis: {context}\n\n"
        "Focus on: background detail, bokeh quality, color accuracy, artifact visibility.\n"
        "Provide your analysis and answer.\n"
    ),
}

# ================= MULTI-CROP EXTRACTION =================
os.makedirs(CROP_DIR, exist_ok=True)

def extract_crops(merged_path, sample_id, suffix):
    """Extract 3 crop regions from a merged image at full resolution.
    
    Merged image layout: [Global View | Detail Crop]
    
    Crops extracted:
      1. detail: right half (the detail/face crop already in the image)
      2. center: center region of the global view (left half)
      3. top:    top region of the global view (left half)
    """
    img = Image.open(merged_path)
    w, h = img.size
    mid = w // 2  # Split point between global and detail
    
    crops = {}
    
    # 1. Detail crop: right half (face/detail - highest value)
    detail = img.crop((mid, 0, w, h))
    detail_path = os.path.join(CROP_DIR, f"{sample_id}_{suffix}_detail.jpg")
    detail.save(detail_path, quality=95)
    crops["detail"] = detail_path
    
    # 2. Center crop: center 60% of the global view (left half)
    gw, gh = mid, h  # global view dimensions
    cx, cy = gw // 2, gh // 2
    cw, ch = int(gw * 0.7), int(gh * 0.7)
    center = img.crop((cx - cw//2, cy - ch//2, cx + cw//2, cy + ch//2))
    center_path = os.path.join(CROP_DIR, f"{sample_id}_{suffix}_center.jpg")
    center.save(center_path, quality=95)
    crops["center"] = center_path
    
    # 3. Top crop: top 50% of the global view
    top = img.crop((0, 0, mid, h // 2))
    top_path = os.path.join(CROP_DIR, f"{sample_id}_{suffix}_top.jpg")
    top.save(top_path, quality=95)
    crops["top"] = top_path
    
    return crops

# ================= SETUP =================
print(f"⏳ Loading model: {BASE_MODEL}")
print(f"   Adapter: {ADAPTER_PATH}")
print(f"   Method: Multi-Crop Zoom-Refine (1 global + 3 crop refinements)")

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

# Pre-extract all crops
print("✂️  Extracting multi-region crops at full resolution...")
all_crops = {}
for sample_id, c0_path, c1_path in tqdm(image_pairs, desc="Cropping"):
    crops_a = extract_crops(c0_path, sample_id, "A")
    crops_b = extract_crops(c1_path, sample_id, "B")
    all_crops[sample_id] = (crops_a, crops_b)

print("🚀 Running Multi-Crop Zoom-Refine Inference (1 global + 3 zoom passes)...")
results = []

req_config = RequestConfig(max_tokens=1024, temperature=0.1)

for i, (sample_id, c0_path, c1_path) in enumerate(tqdm(image_pairs)):
    
    # ===== STEP 1: Global analysis with downscaled merged images =====
    messages_s1 = [
        {'role': 'system', 'content': SYSTEM_PROMPT_STEP1},
        {'role': 'user', 'content': USER_PROMPT_STEP1}
    ]
    req_s1 = InferRequest(messages=messages_s1, images=[c0_path, c1_path])
    resp_s1 = engine.infer([req_s1], req_config)[0]
    step1_response = resp_s1.choices[0].message.content
    
    step1_match = re.search(r'<answer>\s*([AB])\s*</answer>', step1_response, re.IGNORECASE)
    step1_answer = step1_match.group(1).upper() if step1_match else "?"
    
    thinking_match = re.search(r'<thinking>(.*?)</thinking>', step1_response, re.DOTALL)
    context = thinking_match.group(1)[:250].strip() if thinking_match else "No reasoning."
    
    torch.cuda.empty_cache()
    
    # ===== STEP 2: Refine with each crop region =====
    crops_a, crops_b = all_crops[sample_id]
    
    all_votes = [step1_answer]  # Global vote counts
    all_reasoning = [f"[Global] {context}"]
    
    for crop_name in ["detail", "center", "top"]:
        crop_prompt = CROP_PROMPTS[crop_name].format(context=context[:200])
        
        messages_crop = [
            {'role': 'system', 'content': SYSTEM_PROMPT_REFINE},
            {'role': 'user', 'content': crop_prompt}
        ]
        req_crop = InferRequest(messages=messages_crop, images=[crops_a[crop_name], crops_b[crop_name]])
        resp_crop = engine.infer([req_crop], req_config)[0]
        crop_response = resp_crop.choices[0].message.content
        
        crop_match = re.search(r'<answer>\s*([AB])\s*</answer>', crop_response, re.IGNORECASE)
        if crop_match:
            all_votes.append(crop_match.group(1).upper())
        
        crop_thinking = re.search(r'<thinking>(.*?)</thinking>', crop_response, re.DOTALL)
        if crop_thinking:
            all_reasoning.append(f"[{crop_name.title()} Crop] {crop_thinking.group(1)[:200].strip()}")
        
        torch.cuda.empty_cache()
    
    # ===== MAJORITY VOTE across all 4 analyses =====
    vote_counts = Counter(all_votes)
    final_answer = vote_counts.most_common(1)[0][0]
    
    # Build combined reasoning
    combined_thinking = "\n\n".join(all_reasoning)
    combined_response = f"<thinking>\n{combined_thinking}\n</thinking>\n<answer>{final_answer}</answer>"
    
    results.append({
        "images": [f"./images/{sample_id}_merged_c0.jpg", f"./images/{sample_id}_merged_c1.jpg"],
        "solution": combined_response
    })
    
    # Progress info
    if (i + 1) % 5 == 0:
        a_count = sum(1 for r in results if re.search(r'<answer>\s*A\s*</answer>', r.get('solution',''), re.IGNORECASE))
        vote_str = "".join(all_votes)
        print(f"  [{i+1}/{len(image_pairs)}] A:{a_count} B:{i+1-a_count} | Votes:{vote_str}→{final_answer}")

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
