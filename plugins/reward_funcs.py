import re
from typing import List
from swift.plugin.orm import ORM, orms

# 1. BASE ACCURACY JUDGE (The Foundation)
class MCQAccBaseline(ORM):
    def __call__(self, completions: List[str], solution: List[str] = None, **kwargs) -> List[float]:
        rewards = []
        ground_truths = solution if solution is not None else kwargs.get("solution", [])

        for pred_text, gt_text in zip(completions, ground_truths):
            # Extract GT
            gt_match = re.search(r"<answer>\s*([A-Z])\s*</answer>", str(gt_text), re.IGNORECASE)
            clean_gt = gt_match.group(1).upper() if gt_match else None
            # Extract Prediction
            pred_match = re.search(r"<answer>\s*([A-Z])\s*</answer>", pred_text, re.IGNORECASE)
            pred_letter = pred_match.group(1).upper() if pred_match else None

            if clean_gt and pred_letter:
                if clean_gt == pred_letter:
                    rewards.append(1.0)
                else:
                    rewards.append(-1.0) # Heavy penalty for wrong verdict
            else:
                rewards.append(-0.5)
        return rewards

# 2. FORMAT JUDGE (Keeps the XML structure intact)
class FormatRewardORM(ORM):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Strict pattern: Must have thinking AND answer tags in order
        self.pattern = re.compile(r"(?s).*?<thinking>.*?</thinking>\s*<answer>.*?</answer>.*")

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        for completion in completions:
            if self.pattern.match(completion):
                rewards.append(0.5)       # Reward for following rules
            else:
                rewards.append(-1.0)      # Heavy penalty for breaking format
        return rewards

# 3. EXPERT VOCABULARY (Tiered Scoring)
class ExpertVocabORM(ORM):
    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        
        # Tier 1: Basic IQA terms (Score: 0.1)
        basic_terms = [
            "blur", "noise", "sharp", "dark", "bright", "color", "detail", 
            "texture", "clear", "focus"
        ]
        
        # Tier 2: Judge-Level Technical Terms (Score: 0.3 - HIGH VALUE)
        expert_terms = [
            "chromatic aberration", "aliasing", "jpeg artifacts", "ringing artifacts",
            "motion blur", "defocus blur", "gaussian noise", "salt-and-pepper noise",
            "dynamic range", "exposure compensation", "white balance", "saturation",
            "over-sharpening", "blocking", "banding", "quantization", "luma", "chroma",
            "signal-to-noise", "fidelity", "distortion", "vignetting"
        ]

        for completion in completions:
            match = re.search(r"<thinking>(.*?)</thinking>", completion, re.DOTALL)
            if not match:
                rewards.append(0.0)
                continue
            
            content = match.group(1).lower()
            score = 0.0
            
            # Calculate Tier 1
            for word in basic_terms:
                if word in content: score += 0.1
                
            # Calculate Tier 2 (Weighted 3x higher)
            for word in expert_terms:
                if word in content: score += 0.3
            
            # Cap the score at 2.0 so vocabulary doesn't overpower accuracy
            rewards.append(min(score, 2.0))
            
        return rewards

# 4. COMPARATIVE LOGIC JUDGE (Enforces "A vs B" thinking)
class ComparativeSyntaxORM(ORM):
    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        # A judge must COMPARE, not just describe.
        patterns = [
            r"\w+er than",          # sharper than, noisier than
            r"more \w+ than",       # more detailed than
            r"less \w+ than",       # less blurry than
            r"compared to",         # compared to image B
            r"in contrast",         # in contrast to
            r"superior to",         # superior to
            r"inferior to"          # inferior to
        ]
        
        for completion in completions:
            match = re.search(r"<thinking>(.*?)</thinking>", completion, re.DOTALL)
            if not match:
                rewards.append(0.0)
                continue
                
            content = match.group(1).lower()
            count = 0
            for pat in patterns:
                if re.search(pat, content):
                    count += 1
            
            rewards.append(min(count * 0.2, 1.0))
        return rewards

# 5. "NO FLUFF" PENALTY (Punishes Common Text)
class VagueLanguagePenaltyORM(ORM):
    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        # Words a judge should NEVER use
        banned_words = [
            "maybe", "perhaps", "i think", "looks like", "seems to be",
            "nice", "good image", "bad image", "cool", "okay", "sort of",
            "kind of", "pretty", "stuff", "thing"
        ]
        
        for completion in completions:
            match = re.search(r"<thinking>(.*?)</thinking>", completion, re.DOTALL)
            if not match:
                rewards.append(0.0)
                continue
                
            content = match.group(1).lower()
            penalty = 0.0
            
            for word in banned_words:
                if word in content:
                    penalty -= 0.5  # Heavy penalty for fluff words
            
            rewards.append(penalty)
        return rewards

# Register ALL functions
orms["base_acc"] = MCQAccBaseline
orms["format_reward"] = FormatRewardORM
orms["expert_vocab"] = ExpertVocabORM
orms["comparative_logic"] = ComparativeSyntaxORM
orms["no_fluff"] = VagueLanguagePenaltyORM


# ============= NEW REWARD FUNCTIONS =============

# 6. NATURALNESS REWARD (Fixes B-bias toward over-enhanced images)
class NaturalnessRewardORM(ORM):
    """
    Rewards natural/authentic appearance, penalizes over-enhancement.
    This addresses the model's tendency to prefer artificially sharpened images.
    """
    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        
        # Positive: terms indicating natural, authentic quality
        positive_terms = [
            "natural", "realistic", "authentic", "balanced",
            "true-to-life", "organic", "subtle detail", "uniform noise",
            "natural texture", "realistic skin", "balanced sharpness",
            "natural-looking", "well-preserved detail"
        ]
        
        # Negative: terms indicating artificial over-processing
        negative_terms = [
            "over-sharpening", "over-sharpened", "artificial", "unnatural",
            "plastic", "over-processed", "excessive sharpness", "haloing",
            "ringing artifacts", "too sharp", "over-enhanced", "fake",
            "unnaturally smooth", "over-saturated", "artificial texture"
        ]
        
        for completion in completions:
            match = re.search(r"<thinking>(.*?)</thinking>", completion, re.DOTALL)
            if not match:
                rewards.append(0.0)
                continue
            
            content = match.group(1).lower()
            score = 0.0
            
            # Reward positive (natural) terms
            for term in positive_terms:
                if term in content:
                    score += 0.3
            
            # Penalize negative (over-enhanced) terms when model still picks that image
            for term in negative_terms:
                if term in content:
                    score += 0.2  # Still reward recognizing the issue
            
            rewards.append(min(score, 1.5))  # Cap at 1.5
        
        return rewards


# 7. PREFERENCE CONSISTENCY (Ensures reasoning matches answer)
class PreferenceConsistencyORM(ORM):
    """
    Checks if the reasoning in <thinking> aligns with <answer>.
    Penalizes contradictions where model says 'A is better' but answers B.
    """
    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        
        # Patterns indicating preference for A
        a_preference_patterns = [
            r"image a[^b]*(?:is |has |shows |exhibits |demonstrates )(?:better|superior|sharper|clearer|higher|more natural|less noise)",
            r"(?:left|first)[^.]*(?:is |has |shows )(?:better|superior|sharper|clearer)",
            r"image a[^b]*(?:outperforms|surpasses|beats)",
            r"prefer(?:ring|s|red)?\s+(?:image\s+)?a",
            r"a\s+is\s+(?:the\s+)?(?:better|superior|winner)",
        ]
        
        # Patterns indicating preference for B
        b_preference_patterns = [
            r"image b[^a]*(?:is |has |shows |exhibits |demonstrates )(?:better|superior|sharper|clearer|higher|more natural|less noise)",
            r"(?:right|second)[^.]*(?:is |has |shows )(?:better|superior|sharper|clearer)",
            r"image b[^a]*(?:outperforms|surpasses|beats)",
            r"prefer(?:ring|s|red)?\s+(?:image\s+)?b",
            r"b\s+is\s+(?:the\s+)?(?:better|superior|winner)",
        ]
        
        for completion in completions:
            # Extract thinking and answer
            thinking_match = re.search(r"<thinking>(.*?)</thinking>", completion, re.DOTALL)
            answer_match = re.search(r"<answer>\s*([AB])\s*</answer>", completion, re.IGNORECASE)
            
            if not thinking_match or not answer_match:
                rewards.append(0.0)
                continue
            
            thinking = thinking_match.group(1).lower()
            answer = answer_match.group(1).upper()
            
            # Count preference signals
            a_signals = sum(1 for pat in a_preference_patterns if re.search(pat, thinking))
            b_signals = sum(1 for pat in b_preference_patterns if re.search(pat, thinking))
            
            # Check consistency
            if a_signals > b_signals and answer == "A":
                rewards.append(1.0)  # Consistent: reasoning says A, answer is A
            elif b_signals > a_signals and answer == "B":
                rewards.append(1.0)  # Consistent: reasoning says B, answer is B
            elif a_signals > b_signals and answer == "B":
                rewards.append(-1.0)  # INCONSISTENT: reasoning says A, but answered B
            elif b_signals > a_signals and answer == "A":
                rewards.append(-1.0)  # INCONSISTENT: reasoning says B, but answered A
            else:
                rewards.append(0.0)  # Neutral - no clear preference in reasoning
        
        return rewards


# Register new functions
orms["naturalness"] = NaturalnessRewardORM
orms["preference_consistency"] = PreferenceConsistencyORM


# ============= BERT SEMANTIC SIMILARITY (Process-isolated from DeepSpeed) =============

import numpy as np
from concurrent.futures import ProcessPoolExecutor
import os

def _compute_bert_similarities_batch(text_pairs):
    """
    Compute BERT similarities for a batch of text pairs in an isolated process.
    This function runs in a fresh process with no DeepSpeed context.
    BERT is loaded once and reused for all pairs in the batch.
    """
    # Import inside function to ensure fresh imports in child process
    import torch
    from transformers import BertTokenizer, BertModel
    
    # Load BERT fresh (no DeepSpeed interference) - only once for entire batch
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased')
    model.eval()
    device = torch.device('cpu')
    model.to(device)
    
    def get_embedding(text):
        inputs = tokenizer(text, return_tensors='pt', max_length=512, truncation=True, padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            return outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()
    
    # Process all pairs with the same BERT model
    similarities = []
    for text1, text2 in text_pairs:
        try:
            emb1 = get_embedding(text1)
            emb2 = get_embedding(text2)
            similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8)
            similarities.append(float(similarity))
        except Exception as e:
            similarities.append(None)  # Mark failed samples
    
    return similarities


class ReasoningSemanticSimilarityORM(ORM):
    """
    Uses BERT-base to compute semantic similarity between model reasoning and ground truth.
    BERT runs in separate processes to avoid DeepSpeed ZeRO conflicts.
    """
    _log_file = "/home/ovais/Documents/bert_debug.log"
    
    def _log(self, msg):
        """Write debug message to file"""
        with open(self._log_file, 'a') as f:
            import datetime
            f.write(f"[{datetime.datetime.now()}] {msg}\n")
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._log("=== BERT PROCESS-ISOLATED INIT ===")
        self._initialized = True
        self._log("Ready to compute BERT similarities via subprocess")
    
    def compute_similarities_batch(self, text_pairs):
        """Compute BERT similarities for all text pairs in a single subprocess call"""
        import multiprocessing as mp
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as executor:
            future = executor.submit(_compute_bert_similarities_batch, text_pairs)
            return future.result(timeout=300)  # 5 min timeout for batch
    
    def __call__(self, completions: List[str], solution: List[str] = None, **kwargs) -> List[float]:
        """
        WEIGHTED CONDITIONAL Semantic Similarity:
        - Correct answer → Full BERT reward (×1.0)
        - Wrong answer   → Reduced BERT reward (×0.3)
        This rewards text quality always, while making correct answers more rewarding.
        """
        CORRECT_WEIGHT = 1.0
        WRONG_WEIGHT = 0.3
        
        # Check if BERT was successfully initialized
        if not getattr(self, '_initialized', False):
            self._log("BERT not initialized - returning 0.0 for all")
            return [0.0] * len(completions)
        
        # Get solution from either positional arg or kwargs (Swift passes via kwargs)
        ground_truths = solution if solution is not None else kwargs.get("solution", [])
        
        # DEBUG: Log what we're receiving
        self._log(f"__call__ START (WEIGHTED): completions={len(completions)}, ground_truths={len(ground_truths) if ground_truths else 0}")
        
        # Handle case where ground_truths might be empty
        if not ground_truths:
            self._log("ground_truths is EMPTY - returning 0.0 for all")
            return [0.0] * len(completions)
        
        # First pass: extract text pairs and determine correctness weights
        text_pairs = []
        valid_indices = []
        answer_weights = []  # 1.0 for correct, 0.3 for wrong
        
        for i, pred_text in enumerate(completions):
            gt_text = ground_truths[i] if i < len(ground_truths) else ground_truths[0]
            
            # Check answer correctness
            pred_answer_match = re.search(r"<answer>\s*([AB])\s*</answer>", pred_text, re.IGNORECASE)
            gt_answer_match = re.search(r"<answer>\s*([AB])\s*</answer>", str(gt_text), re.IGNORECASE)
            
            is_correct = False
            if pred_answer_match and gt_answer_match:
                is_correct = pred_answer_match.group(1).upper() == gt_answer_match.group(1).upper()
            
            # Extract reasoning from <thinking> tags
            pred_match = re.search(r"<thinking>(.*?)</thinking>", pred_text, re.DOTALL)
            gt_match = re.search(r"<thinking>(.*?)</thinking>", str(gt_text), re.DOTALL)
            
            if pred_match and gt_match:
                pred_reasoning = pred_match.group(1).strip()
                gt_reasoning = gt_match.group(1).strip()
                if pred_reasoning and gt_reasoning:
                    text_pairs.append((pred_reasoning, gt_reasoning))
                    valid_indices.append(i)
                    answer_weights.append(CORRECT_WEIGHT if is_correct else WRONG_WEIGHT)
        
        # Initialize all rewards to 0.0
        rewards = [0.0] * len(completions)
        
        if not text_pairs:
            self._log("No valid text pairs found - returning 0.0 for all")
            return rewards
        
        try:
            # Single subprocess call for all pairs (BERT loaded only once)
            self._log(f"Computing {len(text_pairs)} similarities in subprocess...")
            similarities = self.compute_similarities_batch(text_pairs)
            
            # Map similarities back to rewards with correctness weighting
            for idx, sim, weight in zip(valid_indices, similarities, answer_weights):
                if sim is not None:
                    base_reward = float(sim + 1.0)  # Scale [-1,1] to [0,2]
                    reward = base_reward * weight
                    rewards[idx] = reward
                    status = "CORRECT ×1.0" if weight == CORRECT_WEIGHT else "WRONG ×0.3"
                    self._log(f"Sample {idx}: {status} | similarity={sim:.4f}, reward={reward:.4f}")
                else:
                    self._log(f"Sample {idx}: BERT error, reward=0.0")
        except Exception as e:
            self._log(f"Batch BERT ERROR: {type(e).__name__}: {str(e)}")
        
        self._log(f"__call__ END: returning {len(rewards)} rewards, mean={sum(rewards)/len(rewards) if rewards else 0:.4f}")
        return rewards

    # ==========================================
    # PREVIOUS UNCONDITIONAL __call__ (kept for reference)
    # This version gave constant ~1.92 regardless of answer correctness
    # ==========================================
    # def __call__unconditional(self, completions, solution=None, **kwargs):
    #     ground_truths = solution if solution is not None else kwargs.get("solution", [])
    #     if not ground_truths: return [0.0] * len(completions)
    #     text_pairs, valid_indices = [], []
    #     for i, pred_text in enumerate(completions):
    #         gt_text = ground_truths[i] if i < len(ground_truths) else ground_truths[0]
    #         pred_match = re.search(r"<thinking>(.*?)</thinking>", pred_text, re.DOTALL)
    #         gt_match = re.search(r"<thinking>(.*?)</thinking>", str(gt_text), re.DOTALL)
    #         if pred_match and gt_match:
    #             pred_r, gt_r = pred_match.group(1).strip(), gt_match.group(1).strip()
    #             if pred_r and gt_r:
    #                 text_pairs.append((pred_r, gt_r)); valid_indices.append(i)
    #     rewards = [0.0] * len(completions)
    #     if not text_pairs: return rewards
    #     similarities = self.compute_similarities_batch(text_pairs)
    #     for idx, sim in zip(valid_indices, similarities):
    #         if sim is not None:
    #             rewards[idx] = float(sim + 1.0)  # Always gave ~1.92
    #     return rewards


# ============= ANSWER BALANCE REWARD (Fixes A-Bias) =============

class AnswerBalanceRewardORM(ORM):
    """
    Penalizes when model consistently predicts same answer within a batch.
    This addresses the A-bias problem where model always predicts 'A'.
    """
    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        answers = []
        
        # Extract all answers from batch
        for completion in completions:
            match = re.search(r"<answer>\s*([AB])\s*</answer>", completion, re.IGNORECASE)
            answer = match.group(1).upper() if match else None
            answers.append(answer)
        
        # Count A vs B in batch
        valid_answers = [a for a in answers if a is not None]
        a_count = sum(1 for a in valid_answers if a == "A")
        b_count = sum(1 for a in valid_answers if a == "B")
        total = len(valid_answers)
        
        for answer in answers:
            if answer is None:
                rewards.append(-0.5)  # No valid answer
            elif total > 0 and a_count > 0 and b_count > 0:
                rewards.append(0.3)  # Balanced batch - reward diversity
            elif answer == "A" and a_count == total:
                rewards.append(-0.3)  # All-A batch - penalize
            elif answer == "B" and b_count == total:
                rewards.append(-0.3)  # All-B batch - penalize  
            else:
                rewards.append(0.0)
        
        return rewards


# Register BERT-based and balance rewards
orms["semantic_similarity"] = ReasoningSemanticSimilarityORM
orms["answer_balance"] = AnswerBalanceRewardORM