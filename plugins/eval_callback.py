"""
GRPO Eval Callback - Evaluates on random Phase2 validation images every N steps.
Since we don't have ground truth for eval images, we track A/B distribution.
"""
import os
import re
import glob
import random

import torch
from transformers import TrainerCallback


class AccuracyEvalCallback(TrainerCallback):
    """Pick 10 random eval image pairs, run inference, show A/B distribution."""
    
    def __init__(self, eval_steps=10,
                 images_dir="/home/ovais/Documents/eval_data_piqa/ForPhase2_Validation/images"):
        self.eval_steps = eval_steps
        self.images_dir = images_dir
        self.system_prompt = (
            "You are an expert in Image Quality Assessment (IQA). "
            "Compare the two images (Image A on the left, Image B on the right) provided. "
            "Analyze the differences in detail (texture, noise, sharpness, etc.) using the "
            "<thinking>...</thinking> format, and finally provide a conclusion in <answer>A/B</answer>."
        )
        
        # Collect all image pairs
        c0_files = sorted(glob.glob(os.path.join(images_dir, "*_merged_c0.jpg")))
        self.all_pairs = []
        for c0 in c0_files:
            c1 = c0.replace("_c0.jpg", "_c1.jpg")
            if os.path.exists(c1):
                self.all_pairs.append((c0, c1))
        
        print(f"📋 Eval callback: {len(self.all_pairs)} image pairs found, eval every {eval_steps} steps")
    
    def on_step_end(self, args, state, control, model=None, processing_class=None, **kwargs):
        if state.global_step % self.eval_steps != 0 or state.global_step == 0:
            return
        
        print(f"\n{'='*60}")
        print(f"🔍 EVAL at step {state.global_step}")
        print(f"{'='*60}")
        
        # Pick 10 random pairs
        sample_pairs = random.sample(self.all_pairs, min(10, len(self.all_pairs)))
        
        model.eval()
        a_count = 0
        b_count = 0
        unknown = 0
        
        try:
            from swift.llm.template import get_template
            template = get_template(
                'qwen3_vl',
                processing_class,
                default_system=self.system_prompt
            )
            
            for c0_path, c1_path in sample_pairs:
                name = os.path.basename(c0_path).replace("_merged_c0.jpg", "")
                
                messages = [
                    {'role': 'user', 'content': '<image><image>\nPlease compare the following image pairs. The first pair is the global view, followed by detailed crops.'}
                ]
                
                inputs = template.encode({
                    'messages': messages,
                    'images': [c0_path, c1_path]
                })
                
                input_ids = torch.tensor([inputs['input_ids']], device=model.device)
                
                with torch.no_grad():
                    outputs = model.generate(
                        input_ids=input_ids,
                        max_new_tokens=512,
                        do_sample=False,
                    )
                
                generated_ids = outputs[0][len(inputs['input_ids']):]
                pred_text = processing_class.decode(generated_ids, skip_special_tokens=True)
                
                pred_match = re.search(r'<answer>\s*([AB])\s*</answer>', pred_text, re.IGNORECASE)
                pred = pred_match.group(1).upper() if pred_match else '?'
                
                if pred == 'A':
                    a_count += 1
                elif pred == 'B':
                    b_count += 1
                else:
                    unknown += 1
                
                print(f"  {name}: {pred}")
                torch.cuda.empty_cache()
        
        except Exception as e:
            print(f"  ⚠️ Eval Error: {e}")
            import traceback
            traceback.print_exc()
        
        total = a_count + b_count + unknown
        if total > 0:
            print(f"\n📊 Step {state.global_step}: A={a_count}({100*a_count/total:.0f}%) B={b_count}({100*b_count/total:.0f}%) ?={unknown}")
            # Ideal: ~60% A, ~40% B (matches true test distribution)
            if 50 <= 100*a_count/total <= 70:
                print(f"  ✅ Good balance! Close to true distribution (60/40)")
            elif 100*a_count/total > 70:
                print(f"  ⚠️ Still A-biased")
            else:
                print(f"  ⚠️ Getting B-biased")
        
        print(f"{'='*60}\n")
        
        model.train()
        torch.cuda.empty_cache()


# Register callback for Swift plugin system
def get_trainer_callbacks(**kwargs):
    return [AccuracyEvalCallback(eval_steps=10)]
