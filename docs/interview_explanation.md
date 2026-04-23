# PIQA Challenge — Interview Talking Points (TCS R&I)

---

## 1. Problem Statement

**Challenge:** Perceptual Image Quality Assessment (PIQA) — a competitive benchmark hosted on Codabench.

**Task:** Given a pair of images (Image A and Image B) of the **same subject** (e.g., a person's portrait), determine which image has **better perceptual quality** — considering texture, noise, sharpness, artifacts, skin detail, hair rendering, and overall naturalness.

**Input format:** Each sample provides two "merged" images:
- `c0` — a **global view** (full scene, side-by-side comparison)
- `c1` — a **detail crop** (zoomed-in region, usually face/texture)

**Output format:** A structured response with:
- `<thinking>...</thinking>` — detailed comparative reasoning
- `<answer>A/B</answer>` — final verdict

**Evaluation metric:** Combined score based on **accuracy** (correct A/B prediction) + **reasoning quality** (semantic similarity to expert reasoning).

**Dataset:** 102 image pairs for evaluation, ~100 training samples with expert-annotated answers and reasoning.

---

## 2. Our Approach — Multi-Stage Fine-Tuning Pipeline

### Base Model
**Qwen3-VL (8B)** — a state-of-the-art Vision-Language Model by Alibaba. Chosen because:
- Native multi-image support (crucial for comparing two images simultaneously)
- Strong visual reasoning capabilities
- Manageable size for fine-tuning on a **single V100 32GB GPU**

### Stage 1: Supervised Fine-Tuning (SFT)
- **Goal:** Teach the model the IQA task format and expert-level reasoning
- **Method:** LoRA (Low-Rank Adaptation) with rank=16, targeting **both vision encoder + language model** (key decision — most people only train the language head)
- **Data:** 200 balanced samples (100 A-answers + 100 B-answers, including image-swapped augmentations)
- **Image resolution:** 30 lac pixels (1802×1000) per image — much higher than typical VLM training

### Stage 2: GRPO (Group Relative Policy Optimization)
- **Goal:** Improve reasoning quality through reinforcement learning
- **Method:** Generate multiple responses per sample, reward the best ones
- **Custom reward functions we designed:**

| Reward | Weight | Purpose |
|:---|:---:|:---|
| `base_acc` | 3.0 | Correctness (A/B matches ground truth) |
| `semantic_similarity` | 1.5 | BERT-based comparison with expert reasoning |
| `preference_consistency` | 2.0 | Ensures `<thinking>` reasoning aligns with `<answer>` |
| `expert_vocab` | 0.5 | Rewards IQA terminology (noise, artifact, sharpness) |
| `no_fluff` | 0.5 | Penalizes vague/generic language |

### Stage 3: Smart Inference
- **Majority voting:** Run inference 3× with varying temperatures, take the majority answer
- **Zoom-Refine:** Two-step process — first analyze downscaled global view, then refine with full-resolution detail crops
- **Test-Time Augmentation (TTA):** Run each pair both ways (A,B) and (B,A), use agreement as confidence signal

---

## 3. Challenges Faced & How We Solved Them

### Challenge 1: Position Bias (A-Bias)
**Problem:** Model predicted "A" **85% of the time** regardless of actual image quality. The training data had 59% A answers — the model learned "when in doubt, say A" as a shortcut.

**Diagnosis:**
- Tested multiple GRPO checkpoints → all predicted 84-86% A
- Even multi-crop and zoom-refine gave identical answers (93/102 same)
- The model wasn't truly comparing images — it was memorizing a position preference

**Solution:**
- Created balanced training data (50/50 A/B) by flipping image pairs
- Retrained SFT with gentle learning rate (2e-5) to gradually correct bias
- Result: A-bias reduced from 85% → 75%, accuracy improved to **60.8%**

### Challenge 2: Overcorrection (B-Bias)
**Problem:** When we used aggressive retraining (LR=1e-4, 5 epochs), the model swung from 85% A to **76% B** — opposite bias!

**Insight:** Fine-tuning is a delicate balance. Too gentle = bias persists. Too aggressive = overcorrection. We found the sweet spot at **LR=2e-5, 2-3 epochs**.

### Challenge 3: GPU Memory (OOM Errors)
**Problem:** High-resolution images (30 lac pixels) caused Out-of-Memory errors on V100 32GB. The vision encoder's self-attention scales **quadratically** with pixel count.

**What we tried:**
- CPU offloading (`device_map='auto'`) — didn't help because vision encoder runs as one block on GPU
- Reduced `max_pixels` from 20 lac → 15 lac (fits GPU but loses detail)
- 8-bit quantization (BnB) — reduced model footprint by ~40%

**What worked:** 8-bit quantization + 15 lac pixels for inference, 30 lac pixels for training (with gradient checkpointing)

### Challenge 4: BERT Reward + DeepSpeed Conflict
**Problem:** BERT semantic similarity reward crashed when used with DeepSpeed ZeRO (both try to manage GPU memory).

**Solution:** Ran BERT in a **separate subprocess** using `ProcessPoolExecutor`, completely isolated from the DeepSpeed context. Each BERT computation spawns a fresh process with its own CUDA context.

### Challenge 5: Train-Test Format Mismatch
**Problem:** Training images are pre-merged (left = Image A, right = Image B in one image). Test images come as separate files. Our multi-tile approach (sending 4 separate crops) confused the model because it was trained on 2 merged images.

**Solution:** Kept the 2-image format for inference (matching training), and used a Zoom-Refine approach for detail analysis without changing the input format.

---

## 4. Current Results

| Approach | A% | B% | ACC | Score |
|:---|:---:|:---:|:---:|:---:|
| Original SFT (before GRPO) | 85% | 15% | ~50% | ~0.35 |
| GRPO v5 (semantic BERT) | 85% | 15% | ~50% | ~0.35 |
| Random flipping (45%) | 42% | 58% | ~50% | ~0.35 |
| **Balanced SFT v2 (current)** | **75%** | **25%** | **60.8%** | **0.4604** |
| Ground truth distribution | 60% | 40% | — | — |

**Key takeaway:** Simply balancing the training data improved accuracy from ~50% to 60.8% — proving the model was fundamentally capable but bias was masking its real performance.

---

## 5. What's Next

1. **Continue SFT** for 1 more epoch (currently running) — should reduce A-bias from 75% closer to 60%
2. **GRPO v13** on the improved SFT model — with accuracy reward (3.0) on balanced data to further correct bias + improve reasoning
3. **Test-Time Augmentation** — swap image pairs during inference for robust predictions
4. **Target:** Push accuracy from 60.8% → 70%+ and score from 0.46 → 0.55+

---

## 6. Key Technical Takeaways (Interview Points)

1. **Data bias is more dangerous than model capacity** — a powerful VLM (Qwen3-VL 8B) performed at random chance (50%) due to training data imbalance
2. **RL (GRPO) amplifies existing biases** — if SFT has bias, GRPO makes it worse because the accuracy reward reinforces the majority class
3. **The right approach: fix data first, then RL** — balanced SFT → GRPO gives the best results
4. **Multi-modal models don't automatically "see" quality** — they need explicit training to compare textures, noise, and artifacts
5. **Inference tricks (voting, cropping) cannot fix training problems** — 93/102 predictions were identical across all inference approaches
