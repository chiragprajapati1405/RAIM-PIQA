"""
Flip Image Pairs & Create Balanced Dataset
==========================================
Each training image is a side-by-side composite: [Image A (left) | Image B (right)]
This script:
1. Creates new images with left/right halves swapped: [Image B (left) | Image A (right)]
2. Creates a balanced JSONL dataset with original + flipped entries (A/B answers swapped)

Usage:
    python flip_images_and_data.py

Input:  data/1536/train_90.jsonl + data/1536/test_10.jsonl
Output: data/1536/train_200_balanced.jsonl + *_flipped.jpg images
"""

from PIL import Image
import os
import json
import re
import copy


def flip_image(img_path: str, output_path: str):
    """Swap left and right halves of a side-by-side composite image."""
    img = Image.open(img_path)
    w, h = img.size
    half = w // 2

    left = img.crop((0, 0, half, h))
    right = img.crop((half, 0, w, h))

    flipped = Image.new('RGB', (w, h))
    flipped.paste(right, (0, 0))   # Right half goes to left
    flipped.paste(left, (half, 0)) # Left half goes to right

    flipped.save(output_path, quality=95)


def flip_solution(solution: str) -> str:
    """Swap A↔B and Left↔Right references in thinking and answer tags."""
    # Swap answer tag
    if '<answer>A</answer>' in solution:
        solution = solution.replace('<answer>A</answer>', '<answer>B</answer>')
    elif '<answer>B</answer>' in solution:
        solution = solution.replace('<answer>B</answer>', '<answer>A</answer>')

    # Swap Image A ↔ Image B using placeholders
    solution = solution.replace('Image A', '<<IMG_A>>')
    solution = solution.replace('Image B', '<<IMG_B>>')
    solution = solution.replace('<<IMG_A>>', 'Image B')
    solution = solution.replace('<<IMG_B>>', 'Image A')

    # Swap (Left) ↔ (Right)
    solution = solution.replace('(Left)', '<<L>>')
    solution = solution.replace('(Right)', '<<R>>')
    solution = solution.replace('<<L>>', '(Right)')
    solution = solution.replace('<<R>>', '(Left)')

    # Swap A/Left ↔ B/Right patterns
    solution = solution.replace('A/Right', '<<AR>>')
    solution = solution.replace('B/Left', '<<BL>>')
    solution = solution.replace('A/Left', '<<AL>>')
    solution = solution.replace('B/Right', '<<BR>>')
    solution = solution.replace('<<AR>>', 'B/Left')
    solution = solution.replace('<<BL>>', 'A/Right')
    solution = solution.replace('<<AL>>', 'B/Right')
    solution = solution.replace('<<BR>>', 'A/Left')

    return solution


def main():
    # --- Config ---
    input_files = ['data/1536/train_90.jsonl', 'data/1536/test_10.jsonl']
    output_file = 'data/1536/train_200_balanced.jsonl'

    # --- Step 1: Load all original data ---
    all_original = []
    all_imgs = set()
    for fname in input_files:
        with open(fname) as f:
            for line in f:
                entry = json.loads(line)
                all_original.append(entry)
                for img in entry.get('images', []):
                    all_imgs.add(img)

    print(f"Original samples: {len(all_original)}")
    print(f"Unique image files: {len(all_imgs)}")

    # --- Step 2: Flip all images ---
    print("\nFlipping images...")
    flipped_count = 0
    errors = 0
    for img_path in sorted(all_imgs):
        base, ext = os.path.splitext(img_path)
        flipped_path = base + '_flipped' + ext

        if os.path.exists(flipped_path):
            flipped_count += 1
            continue

        try:
            flip_image(img_path, flipped_path)
            flipped_count += 1
        except Exception as e:
            print(f"  ERROR: {img_path} -> {e}")
            errors += 1

    print(f"  Flipped: {flipped_count} | Errors: {errors}")

    # --- Step 3: Create balanced JSONL ---
    print("\nCreating balanced dataset...")
    augmented = []
    for entry in all_original:
        # Add original
        augmented.append(entry)

        # Create flipped version
        flipped = copy.deepcopy(entry)

        # Point to flipped image files
        new_images = []
        for img_path in flipped['images']:
            base, ext = os.path.splitext(img_path)
            new_images.append(base + '_flipped' + ext)
        flipped['images'] = new_images

        # Flip solution text (swap A/B references and answer)
        flipped['solution'] = flip_solution(flipped['solution'])

        augmented.append(flipped)

    # --- Step 4: Verify ---
    a = sum(1 for d in augmented if '<answer>A</answer>' in d.get('solution', ''))
    b = sum(1 for d in augmented if '<answer>B</answer>' in d.get('solution', ''))
    missing = sum(1 for d in augmented for img in d['images'] if not os.path.exists(img))

    print(f"\n=== Result ===")
    print(f"  Total samples: {len(augmented)}")
    print(f"  A answers: {a} ({a/len(augmented)*100:.1f}%)")
    print(f"  B answers: {b} ({b/len(augmented)*100:.1f}%)")
    print(f"  Missing images: {missing}")

    # Show example
    print(f"\n=== Example (Original) ===")
    print(f"  Images: {augmented[0]['images']}")
    print(f"  Solution: {augmented[0]['solution'][:200]}...")
    print(f"\n=== Example (Flipped) ===")
    print(f"  Images: {augmented[1]['images']}")
    print(f"  Solution: {augmented[1]['solution'][:200]}...")

    # --- Step 5: Save ---
    with open(output_file, 'w') as f:
        for entry in augmented:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    print(f"\n✅ Saved {len(augmented)} samples to {output_file}")


if __name__ == '__main__':
    main()
