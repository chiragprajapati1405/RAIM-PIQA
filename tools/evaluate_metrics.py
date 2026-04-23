import os
import sys

# --- 1. MEMORY SAFETY & OPTIMIZATION (Prevents OOM Crashes) ---
# We force these settings to ensure the script runs safely on your 32GB GPU
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["IMAGE_MAX_TOKEN_NUM"] = "2560" 

import json
import csv
import torch
import re
import numpy as np
from swift.llm import PtEngine, RequestConfig, InferRequest
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from tqdm import tqdm

# ================= CONFIGURATION =================
# 1. Model Paths
BASE_MODEL = "/mnt/sdb1/Chirag/sft_final_model-merged"
ADAPTER_PATH = "/home/ovais/Documents/output/qwen3_8b_grpo_v3_fast_AG/v1-20260206-002035/checkpoint-44"

# 2. Test Data
TEST_FILE = "/home/ovais/Documents/data/1536/test_10.jsonl" 

# ================= PROMPTS =================
# The Expert Persona (System Prompt)
SYSTEM_PROMPT = (
    "You are an expert in Image Quality Assessment (IQA). "
    "Compare the two images (Image A on the left, Image B on the right) provided. "
    "Analyze the differences in detail (texture, noise, sharpness, etc.) using the <thinking>...</thinking> format, "
    "and finally provide a conclusion in <answer>A/B</answer>."
)

# The Input Formatting (User Prompt Prefix)
USER_PROMPT_PREFIX = (
    "<image><image>\n"
    "Please compare the following image pairs. The first pair is the global view, followed by detailed crops.\n"
)

# ================= SETUP =================
print(f"⏳ Loading GRPO Model from {ADAPTER_PATH}...")

# Load model with 8-bit quantization to save memory (Matches your successful CLI run)
engine = PtEngine(
    BASE_MODEL, 
    adapters=[ADAPTER_PATH], 
    max_batch_size=1, 
    dtype=torch.float16,    # Use float16 for speed/memory
    quant_method='bnb',     # Use bitsandbytes
    quant_bits=8            # 8-bit mode (Critical for 32GB GPU)
)

scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
smoothie = SmoothingFunction().method4

def parse_response(text):
    """
    Extracts reasoning and final answer based on format:
    <thinking>...</thinking>
    <answer>A/B</answer>
    """
    # 1. Extract Thinking
    thinking_match = re.search(r"<thinking>(.*?)</thinking>", text, re.DOTALL)
    thinking = thinking_match.group(1).strip() if thinking_match else ""
    
    # 2. Extract Answer
    answer_match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if answer_match:
        answer = answer_match.group(1).strip().upper()
        if "A" in answer: answer = "A"
        elif "B" in answer: answer = "B"
    else:
        # Fallback
        clean_text = text.strip().upper()
        if "(A)" in clean_text or "IMAGE 1" in clean_text: answer = "A"
        elif "(B)" in clean_text or "IMAGE 2" in clean_text: answer = "B"
        else: answer = "Unknown"
        
    return thinking, answer

# ================= MAIN EVALUATION =================
results = {"correct": 0, "total": 0, "bleu": [], "rouge": []}
logs = []

print("🚀 Running Inference on Unseen Data...")

with open(TEST_FILE, 'r') as f:
    lines = f.readlines()

for i, line in enumerate(tqdm(lines)):
    try:
        data = json.loads(line)
        
        # 1. Get Images
        images = data.get('images', [])
        
        # 2. Construct Messages (System + User)
        # We ignore the 'user' content from JSON and use your fixed prompt structure
        # OR we can append the JSON content to your prefix if needed. 
        # Here we use the Prefix + Original Content logic:
        
        original_user_content = ""
        for msg in data.get('messages', []):
            if msg['role'] == 'user':
                original_user_content = msg['content']
                break
        
        # Combine your prefix with any specific text from the dataset
        full_user_prompt = USER_PROMPT_PREFIX + original_user_content.replace("<image>", "").strip()
        
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': full_user_prompt}
        ]
        
        # 3. Ground Truth
        gt_raw = data.get('solution', '')
        gt_thinking, gt_answer = parse_response(gt_raw)
        
        # 4. Inference
        # max_length=4096 ensures we don't reserve 11GB for context
        req_config = RequestConfig(max_tokens=1024, temperature=0.1) 
        req = InferRequest(messages=messages, images=images)
        
        resp_obj = engine.infer([req], req_config)[0]
        pred_raw = resp_obj.choices[0].message.content
        
        # 5. Parsing & Metrics
        pred_thinking, pred_answer = parse_response(pred_raw)
        
        is_correct = False
        if gt_answer in ["A", "B"]:
            is_correct = (pred_answer == gt_answer)
            results["correct"] += 1 if is_correct else 0
            results["total"] += 1
        
        b_score = 0.0
        r_score = 0.0
        if gt_thinking and pred_thinking:
            b_score = sentence_bleu([gt_thinking.split()], pred_thinking.split(), weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
            r_score = scorer.score(gt_thinking, pred_thinking)['rougeL'].fmeasure
            results["bleu"].append(b_score)
            results["rouge"].append(r_score)
        
        logs.append({
            "id": i+1,
            "ground_truth_reasoning": gt_thinking,
            "model_reasoning": pred_thinking,
            "ground_truth_answer": gt_answer,
            "model_answer": pred_answer,
            "is_correct": is_correct,
            "bleu_score": b_score,
            "rouge_score": r_score
        })
        
        # Periodic Cleanup
        if i % 5 == 0:
            torch.cuda.empty_cache()
            
    except Exception as e:
        print(f"⚠️ Error processing line {i}: {e}")
        torch.cuda.empty_cache()

# ================= FINAL REPORT =================
if results["total"] > 0:
    acc = results["correct"] / results["total"]
    avg_bleu = np.mean(results["bleu"]) if results["bleu"] else 0.0
    avg_rouge = np.mean(results["rouge"]) if results["rouge"] else 0.0

    print("\n" + "="*50)
    print(f"📊 FINAL RESULTS (N={results['total']})")
    print("="*50)
    print(f"✅ Preference Accuracy (ACC): {acc:.1%} ({results['correct']}/{results['total']})")
    print(f"📘 Reasoning BLEU-4:        {avg_bleu:.4f}")
    print(f"📕 Reasoning ROUGE-L:       {avg_rouge:.4f}")
    print("="*50)

    with open("eval_results_for_judge.json", "w") as f:
        json.dump(logs, f, indent=4)
    print("💾 Detailed logs saved to 'eval_results_for_judge.json'")
    
    # Calculate bias metrics
    a_total = sum(1 for log in logs if log["ground_truth_answer"] == "A")
    b_total = sum(1 for log in logs if log["ground_truth_answer"] == "B")
    a_correct = sum(1 for log in logs if log["ground_truth_answer"] == "A" and log["is_correct"])
    b_correct = sum(1 for log in logs if log["ground_truth_answer"] == "B" and log["is_correct"])
    pred_a = sum(1 for log in logs if log["model_answer"] == "A")
    pred_b = sum(1 for log in logs if log["model_answer"] == "B")
    
    # Save everything to ONE CSV file
    csv_file = "eval_results_complete.csv"
    with open(csv_file, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Section 1: Summary Metrics
        writer.writerow(["=== SUMMARY METRICS ===", ""])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Total Samples", results["total"]])
        writer.writerow(["Correct Predictions", results["correct"]])
        writer.writerow(["Accuracy", f"{acc:.2%}"])
        writer.writerow(["Average BLEU-4", f"{avg_bleu:.4f}"])
        writer.writerow(["Average ROUGE-L", f"{avg_rouge:.4f}"])
        writer.writerow(["", ""])
        writer.writerow(["--- Bias Analysis ---", ""])
        writer.writerow(["GT=A Total", a_total])
        writer.writerow(["GT=A Correct", a_correct])
        writer.writerow(["GT=A Accuracy", f"{a_correct/a_total:.2%}" if a_total > 0 else "N/A"])
        writer.writerow(["GT=B Total", b_total])
        writer.writerow(["GT=B Correct", b_correct])
        writer.writerow(["GT=B Accuracy", f"{b_correct/b_total:.2%}" if b_total > 0 else "N/A"])
        writer.writerow(["Predicted A", pred_a])
        writer.writerow(["Predicted B", pred_b])
        writer.writerow(["", ""])
        writer.writerow(["", ""])
        
        # Section 2: Detailed Results
        writer.writerow(["=== DETAILED RESULTS ===", "", "", "", "", "", "", ""])
        writer.writerow([
            "ID", "GT Answer", "Model Answer", "Correct", 
            "BLEU-4", "ROUGE-L", "GT Reasoning", "Model Reasoning"
        ])
        for log in logs:
            writer.writerow([
                log["id"],
                log["ground_truth_answer"],
                log["model_answer"],
                log["is_correct"],
                f"{log['bleu_score']:.4f}",
                f"{log['rouge_score']:.4f}",
                log["ground_truth_reasoning"],
                log["model_reasoning"]
            ])
    
    print(f"� Complete CSV saved to '{csv_file}'")
else:
    print("❌ No valid samples processed. Check your JSON format.")