import re
from typing import List
from swift.plugin.orm import ORM, orms

# ============================================
# V9 Simplified Reward Functions
# Based on VLM-R1 paper (arxiv.org/abs/2504.07615)
# 2 binary rewards: Accuracy + Reasoning Consistency
# ============================================

# 1. ACCURACY REWARD (Binary: 0 or 1)
class AccuracyORM(ORM):
    """
    Simple binary accuracy reward.
    Correct answer = 1.0, Wrong answer = 0.0
    No negative penalties — GRPO's relative advantage handles penalization.
    """
    def __call__(self, completions: List[str], solution: List[str] = None, **kwargs) -> List[float]:
        rewards = []
        ground_truths = solution if solution is not None else kwargs.get("solution", [])

        for pred_text, gt_text in zip(completions, ground_truths):
            # Extract ground truth answer
            gt_match = re.search(r"<answer>\s*([A-Z])\s*</answer>", str(gt_text), re.IGNORECASE)
            clean_gt = gt_match.group(1).upper() if gt_match else None

            # Extract predicted answer
            pred_match = re.search(r"<answer>\s*([A-Z])\s*</answer>", pred_text, re.IGNORECASE)
            pred_letter = pred_match.group(1).upper() if pred_match else None

            if clean_gt and pred_letter:
                rewards.append(1.0 if clean_gt == pred_letter else 0.0)
            else:
                rewards.append(0.0)

        return rewards


# 2. REASONING CONSISTENCY REWARD (Binary: 0 or 1)
class ConsistencyORM(ORM):
    """
    Checks if the reasoning in <thinking> is consistent with the <answer>.
    Prevents blind guessing by ensuring the model's analysis supports its choice.
    
    Logic:
    - Extract which image the reasoning favors (A or B)
    - Check if that matches the <answer>
    - Consistent = 1.0, Inconsistent = 0.0, Can't determine = 0.5
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Patterns that indicate which image is favored in reasoning
        # "Image A ... better/superior/higher/clearer/sharper"
        # "Image B ... smoother/noisier/worse/lower" (means A is better)
        self.a_better_patterns = [
            r"Image A.*?(?:better|superior|higher|clearer|sharper|more natural|more detailed|finer|less noise|less artifact|cleaner)",
            r"Image B.*?(?:worse|inferior|lower|noisier|smoother|blurrier|more artifact|less detailed|over-smooth|degraded|smearing|loss of)",
            r"(?:Left|Image A).*?(?:outperforms|surpasses|exceeds)",
        ]
        self.b_better_patterns = [
            r"Image B.*?(?:better|superior|higher|clearer|sharper|more natural|more detailed|finer|less noise|less artifact|cleaner)",
            r"Image A.*?(?:worse|inferior|lower|noisier|smoother|blurrier|more artifact|less detailed|over-smooth|degraded|smearing|loss of)",
            r"(?:Right|Image B).*?(?:outperforms|surpasses|exceeds)",
        ]

    def _get_reasoning_preference(self, thinking_text: str) -> str:
        """Determine which image the reasoning favors: 'A', 'B', or 'unknown'"""
        a_score = 0
        b_score = 0

        for pattern in self.a_better_patterns:
            a_score += len(re.findall(pattern, thinking_text, re.IGNORECASE))
        for pattern in self.b_better_patterns:
            b_score += len(re.findall(pattern, thinking_text, re.IGNORECASE))

        if a_score > b_score:
            return 'A'
        elif b_score > a_score:
            return 'B'
        else:
            return 'unknown'

    def __call__(self, completions: List[str], **kwargs) -> List[float]:
        rewards = []
        for completion in completions:
            # Extract thinking section
            think_match = re.search(r"<thinking>(.*?)</thinking>", completion, re.DOTALL | re.IGNORECASE)
            # Extract answer
            ans_match = re.search(r"<answer>\s*([A-Z])\s*</answer>", completion, re.IGNORECASE)

            if not think_match or not ans_match:
                rewards.append(0.0)
                continue

            thinking = think_match.group(1)
            answer = ans_match.group(1).upper()

            # Determine which image the reasoning favors
            reasoning_pref = self._get_reasoning_preference(thinking)

            if reasoning_pref == 'unknown':
                # Can't determine preference — give partial credit
                rewards.append(0.5)
            elif reasoning_pref == answer:
                # Reasoning matches answer — consistent!
                rewards.append(1.0)
            else:
                # Reasoning says A but answers B (or vice versa) — inconsistent!
                rewards.append(0.0)

        return rewards


# Register reward functions with Swift
orms['accuracy'] = AccuracyORM
orms['consistency'] = ConsistencyORM
