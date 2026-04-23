#!/usr/bin/env python3
"""
Convert eval_results_for_judge.json to a single CSV file with all details and summary.
Recalculates BLEU/ROUGE if not present in JSON.
"""

import json
import csv
import os
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# Files
JSON_FILE = "eval_results_for_judge.json"
CSV_FILE = "eval_results_complete.csv"

def convert_json_to_csv():
    if not os.path.exists(JSON_FILE):
        print(f"❌ {JSON_FILE} not found.")
        return
    
    with open(JSON_FILE, 'r') as f:
        logs = json.load(f)
    
    print(f"📂 Loaded {len(logs)} records from {JSON_FILE}")
    
    # Setup scorers for BLEU/ROUGE calculation
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    smoothie = SmoothingFunction().method4
    
    # Calculate/recalculate BLEU and ROUGE for each sample
    for log in logs:
        gt = log.get("ground_truth_reasoning", "")
        pred = log.get("model_reasoning", "")
        
        if gt and pred:
            log["bleu_score"] = sentence_bleu(
                [gt.split()], pred.split(), 
                weights=(0.25, 0.25, 0.25, 0.25), 
                smoothing_function=smoothie
            )
            log["rouge_score"] = scorer.score(gt, pred)['rougeL'].fmeasure
        else:
            log["bleu_score"] = 0.0
            log["rouge_score"] = 0.0
    
    # Calculate summary metrics
    total = len([l for l in logs if l["ground_truth_answer"] in ["A", "B"]])
    correct = sum(1 for l in logs if l["is_correct"])
    acc = correct / total if total > 0 else 0
    
    bleu_scores = [l["bleu_score"] for l in logs]
    rouge_scores = [l["rouge_score"] for l in logs]
    avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0
    avg_rouge = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0
    
    a_total = sum(1 for l in logs if l["ground_truth_answer"] == "A")
    b_total = sum(1 for l in logs if l["ground_truth_answer"] == "B")
    a_correct = sum(1 for l in logs if l["ground_truth_answer"] == "A" and l["is_correct"])
    b_correct = sum(1 for l in logs if l["ground_truth_answer"] == "B" and l["is_correct"])
    pred_a = sum(1 for l in logs if l["model_answer"] == "A")
    pred_b = sum(1 for l in logs if l["model_answer"] == "B")
    
    # Write single CSV with everything
    with open(CSV_FILE, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Section 1: Summary Metrics
        writer.writerow(["=== SUMMARY METRICS ===", ""])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Total Samples", total])
        writer.writerow(["Correct Predictions", correct])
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
    
    print(f"✅ Complete results saved to '{CSV_FILE}'")
    
    # Console summary
    print("\n" + "="*50)
    print("📊 EVALUATION SUMMARY")
    print("="*50)
    print(f"✅ Accuracy: {acc:.2%} ({correct}/{total})")
    print(f"📘 BLEU-4:   {avg_bleu:.4f}")
    print(f"📕 ROUGE-L:  {avg_rouge:.4f}")
    print(f"GT=A: {a_correct}/{a_total} ({a_correct/a_total:.1%})" if a_total > 0 else "GT=A: N/A")
    print(f"GT=B: {b_correct}/{b_total} ({b_correct/b_total:.1%})" if b_total > 0 else "GT=B: N/A")
    print(f"Predictions: A={pred_a}, B={pred_b}")
    print("="*50)

if __name__ == "__main__":
    convert_json_to_csv()
