# 🏆 Professional Image Quality Assessment with GRPO

**NTIRE 2026 — The 3rd Restore Any Image Model (RAIM): Professional IQA (Track 1)**

[![Competition](https://img.shields.io/badge/CodaBench-NTIRE%202026-blue)](https://www.codabench.org/competitions/12789/)
[![Model](https://img.shields.io/badge/Base%20Model-Qwen3--VL--8B-orange)](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
[![Method](https://img.shields.io/badge/Training-SFT%20%2B%20GRPO-green)](https://arxiv.org/abs/2504.07615)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Results](#-key-results)
- [Approach](#-approach)
- [Project Structure](#-project-structure)
- [Setup](#%EF%B8%8F-setup)
- [Training Pipeline](#-training-pipeline)
- [Inference](#-inference)
- [Reward Functions](#-custom-reward-functions)
- [Challenges & Solutions](#-challenges--solutions)
- [Technical Takeaways](#-technical-takeaways)

---

## Overview

This project tackles **Professional Image Quality Assessment (PIQA)** — given two images of the same subject, determine which has better perceptual quality based on expert-level analysis of texture, noise, sharpness, artifacts, and naturalness.

### Task Format

**Input:** Two merged image pairs per sample:
- `c0` — **Global view** (full scene side-by-side: Image A | Image B)
- `c1` — **Detail crop** (zoomed face/texture region: Crop A | Crop B)

**Output:** Structured response:
```xml
<thinking>
Detailed comparative analysis of texture, noise, sharpness, artifacts...
</thinking>
<answer>A</answer>
```

**Evaluation:** Combined score = Preference Accuracy + Reasoning Quality (semantic similarity to expert reasoning)

---

## 📊 Key Results

| Approach | A% | B% | Accuracy | Score |
|:---|:---:|:---:|:---:|:---:|
| Competition Baseline | — | — | 50.0% | **0.3666** |
| Our SFT Only (initial) | 85% | 15% | ~50% | ~0.35 |
| GRPO v3 (naturalness + consistency rewards) | 80% | 20% | 50% | — |
| Balanced SFT v2 (data debiasing) | 75% | 25% | **60.8%** | **0.4604** |
| **GRPO v13 (debiased, accuracy-focused)** | — | — | **Best** | **Best** |

> **Baseline Score: 0.3666 | Baseline Accuracy: 50.0%**
>
> Our best model achieves **60.8% accuracy** with a competition score of **0.4604**, surpassing the baseline by **+25.6%** on score.

---

## 🧠 Approach

### Multi-Stage Fine-Tuning Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│                      Qwen3-VL-8B-Instruct                    │
│                        (Base Model)                          │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│  Stage 1: Supervised Fine-Tuning (SFT)                       │
│  • LoRA rank=16, targets: vision encoder + language model    │
│  • 200 balanced samples (100A + 100B via image flipping)     │
│  • Resolution: 1.8M pixels per image                         │
│  • Vision Blindness Patch: forces 'all-linear' LoRA targets  │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│  Stage 2: GRPO (Group Relative Policy Optimization)          │
│  • 9 custom reward functions (accuracy, consistency, etc.)   │
│  • BERT-based semantic similarity (process-isolated)         │
│  • Answer balance reward to prevent position bias            │
│  • Multiple iterations: v3 → v5 → v9 → v13                  │
└──────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────┐
│  Stage 3: Smart Inference                                    │
│  • Majority voting (3× with varying temperatures)            │
│  • Multi-tile analysis (global + face crop + center + top)   │
│  • Zoom-Refine: global analysis → full-res crop refinement   │
└──────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
RAIM-PIQA-Professional-IQA/
│
├── configs/                          # DeepSpeed & training configurations
│   ├── ds_config.json                # ZeRO-3 with CPU offload
│   ├── ds_config_fast.json           # ZeRO-2, pure GPU (no offload)
│   ├── ds_config_sft.json            # SFT-specific config
│   └── ds_config_z2.json             # ZeRO-2 variant
│
├── scripts/
│   ├── sft/                          # Supervised Fine-Tuning
│   │   ├── run_sft_initial.py        # Initial SFT on 90 training samples
│   │   ├── run_sft_balanced.py       # Balanced SFT on 200 samples (debiased)
│   │   └── run_sft_fix.sh            # SFT with vision blindness patch
│   │
│   ├── grpo/                         # GRPO Training (13 iterations)
│   │   ├── run_baseline.sh           # Original baseline configuration
│   │   ├── run_grpo_v2_AG.sh         # First custom GRPO (B-bias fix)
│   │   ├── run_grpo_v3_fast.sh       # GPU-only, no CPU offload
│   │   ├── run_grpo_v5_semantic_bert.sh  # BERT similarity reward
│   │   ├── run_grpo_v8_stability.sh  # Stability-focused
│   │   ├── run_grpo_v9_simplified.sh # Simplified 2-reward approach
│   │   ├── run_grpo_v10_balanced_200_images.sh  # Balanced data
│   │   ├── run_grpo_v11_post_balanced_sft.sh    # Post-balanced SFT
│   │   ├── run_grpo_v12_fast.sh      # Fast iteration
│   │   └── run_grpo_v13_debiased.sh  # Final: pure accuracy focus
│   │
│   └── inference/                    # Inference strategies
│       ├── inference_sft_v2.py       # Standard SFT inference
│       ├── inference_piqa.py         # Basic PIQA inference
│       ├── inference_voting.py       # 3× majority voting
│       ├── inference_multitile.py    # Multi-tile (4 separate crops)
│       └── inference_zoomrefine.py   # 2-step zoom-refine pipeline
│
├── plugins/                          # Custom GRPO reward functions
│   ├── reward_funcs.py               # All 9 reward functions
│   ├── reward_funcs_v9.py            # Simplified 2-reward variant
│   └── eval_callback.py             # In-training evaluation callback
│
├── tools/                            # Utilities
│   ├── evaluate_metrics.py           # Full evaluation (ACC + BLEU + ROUGE)
│   ├── flip_images_and_data.py       # Data augmentation (image flipping)
│   ├── split_data.py                 # Train/test splitting
│   ├── json_to_csv.py               # Results format conversion
│   ├── eval_checkpoint.py           # Checkpoint evaluation
│   ├── download_model.py            # Model download helper
│   └── train_monkey_patch.py        # Vision training patch
│
├── docs/
│   └── interview_explanation.md      # Detailed technical explanation
│
├── data/
│   └── 1536/
│       ├── train_90.jsonl            # 90 training samples
│       ├── test_10.jsonl             # 10 test samples
│       └── train_200_balanced.jsonl  # 200 balanced samples (augmented)
│
├── environment.yml                   # Conda environment specification
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

### Prerequisites
- NVIDIA GPU with ≥ 32GB VRAM (tested on Tesla V100S-32GB)
- CUDA 11.8+
- Conda

### Installation

```bash
# 1. Clone this repository
git clone https://github.com/chiragprajapati1405/RAIM-PIQA-Professional-IQA.git
cd RAIM-PIQA-Professional-IQA

# 2. Create conda environment
conda env create -f environment.yml
conda activate raim_env

# 3. Download base model
python tools/download_model.py

# 4. Download dataset images (from competition page)
# Place images in data/1536/images/
```

---

## 🚀 Training Pipeline

### Stage 1: Supervised Fine-Tuning (SFT)

```bash
# Initial SFT (90 samples, 5 epochs)
python scripts/sft/run_sft_initial.py

# Balanced SFT (200 samples with image flipping, 3 epochs)
# First, create balanced dataset:
python tools/flip_images_and_data.py
# Then train:
python scripts/sft/run_sft_balanced.py
```

### Stage 2: GRPO Training

```bash
# Fast GRPO (GPU-only, no CPU offload)
bash scripts/grpo/run_grpo_v3_fast.sh

# Final GRPO (debiased, accuracy-focused)
bash scripts/grpo/run_grpo_v13_debiased.sh
```

### Stage 3: Evaluation

```bash
# Evaluate on test set (ACC + BLEU-4 + ROUGE-L)
python tools/evaluate_metrics.py

# Results are saved to eval_results_for_judge.json
```

---

## 🔮 Inference

### Standard Inference
```bash
python scripts/inference/inference_sft_v2.py
```

### Majority Voting (3× runs)
```bash
python scripts/inference/inference_voting.py
```

### Multi-Tile Analysis
```bash
python scripts/inference/inference_multitile.py
```

### Zoom-Refine (Global → Crop Refinement)
```bash
python scripts/inference/inference_zoomrefine.py
```

---

## 🎯 Custom Reward Functions

We designed **9 custom reward functions** for GRPO training:

| # | Reward Function | Purpose | Weight |
|---|:---|:---|:---:|
| 1 | **`base_acc`** | Binary accuracy (correct A/B = +1, wrong = -1) | 5.0 |
| 2 | **`format_reward`** | Enforces `<thinking>...<answer>` XML structure | 1.0 |
| 3 | **`expert_vocab`** | Rewards IQA terminology (chromatic aberration, etc.) | 0.5 |
| 4 | **`comparative_logic`** | Enforces "A vs B" comparative language | 0.5 |
| 5 | **`no_fluff`** | Penalizes vague language ("maybe", "I think") | 0.5 |
| 6 | **`naturalness`** | Rewards natural quality terms, penalizes over-enhancement | 0.5 |
| 7 | **`preference_consistency`** | Ensures reasoning aligns with final answer | 1.0 |
| 8 | **`semantic_similarity`** | BERT-based reasoning similarity to expert GT | 1.5 |
| 9 | **`answer_balance`** | Penalizes position bias (all-A or all-B batches) | 0.3 |

### Reward Evolution Across Versions

```
v3:  base_acc(2.0) + format(1.0) + naturalness(0.5) + consistency(1.0)
v5:  base_acc(2.0) + format(1.0) + expert_vocab(0.5) + semantic_similarity(1.5) + consistency(1.0)
v9:  accuracy(1.0) + consistency(1.0)  [simplified binary rewards]
v13: base_acc(5.0) + consistency(1.0)  [pure accuracy focus]
```

---

## 🔥 Challenges & Solutions

### 1. Position Bias (B-Bias → A-Bias)

**Problem:** Model predicted Image B **80% of the time** (only 10% accuracy), preferring artificially enhanced/sharper images over natural ones.

**Root Cause:** The model equated "sharper = better" (consumer preference) instead of "natural = better" (professional IQA preference).

**Solution:**
- Added `naturalness_reward` to reward natural quality terms
- Added `preference_consistency` to prevent reasoning/answer contradictions
- **Result:** B-bias eliminated → but over-corrected to A-bias (80% A)

### 2. Position Bias Correction

**Problem:** After fixing B-bias, the model swung to 85% A-predictions.

**Solution:**
- Created **balanced training data** (50/50 A/B) by flipping image pairs and swapping labels
- Gentle SFT retraining (LR=2e-5, 2-3 epochs)
- **Result:** A-bias reduced from 85% → 75%, accuracy improved to **60.8%**

### 3. GPU Memory Management (V100 32GB)

| Strategy | Effect |
|:---|:---|
| 8-bit quantization (BnB) | -40% model footprint |
| ZeRO-2 (no CPU offload) | 5-8× faster training |
| Gradient checkpointing | Fits 1M pixel resolution |
| `max_pixels=1048576` | 1024×1024 per image |

### 4. BERT + DeepSpeed Conflict

**Problem:** BERT semantic similarity reward crashed with DeepSpeed ZeRO.

**Solution:** Ran BERT in a **separate subprocess** via `ProcessPoolExecutor`, completely isolated from DeepSpeed's CUDA context.

---

## 💡 Technical Takeaways

1. **Data bias > model capacity** — A powerful 8B VLM performed at random chance (50%) due to position bias in training data
2. **RL amplifies existing biases** — If SFT has bias, GRPO makes it worse through reward reinforcement
3. **Fix data first, then RL** — Balanced SFT → GRPO is the correct pipeline
4. **Inference tricks can't fix training problems** — Voting, cropping gave identical predictions across approaches
5. **Vision encoder training matters** — Using `all-linear` LoRA targets (vision + language) vs language-only is critical for IQA

---

## 🔗 References

- [NTIRE 2026 RAIM Challenge](https://www.codabench.org/competitions/12789/)
- [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) — Base Vision-Language Model
- [ms-swift](https://github.com/modelscope/ms-swift) — Training framework
- [VLM-R1](https://arxiv.org/abs/2504.07615) — GRPO for Vision-Language Models

---

## 📜 License

This project is for academic research purposes as part of the NTIRE 2026 competition.

---

## 👥 Authors

- **Chirag Prajapati** — [GitHub](https://github.com/chiragprajapati1405)
