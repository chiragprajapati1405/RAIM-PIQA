import random
import os

# 1. Define Paths
# Make sure your original file is exactly at this path
input_path = "/home/ovais/Documents/data/1536/train_sft_1536.jsonl"
train_output = "/home/ovais/Documents/data/1536/train_sft_90.jsonl"
test_output = "/home/ovais/Documents/data/1536/test_sft_10.jsonl"

# 2. Check if file exists
if not os.path.exists(input_path):
    print(f"ERROR: Could not find {input_path}")
    print("Please check where you uploaded your jsonl file.")
    exit(1)

# 3. Read and Shuffle
print(f"Reading from {input_path}...")
with open(input_path, 'r') as f:
    lines = f.readlines()

random.seed(42) # This ensures you get the same split every time you run it
random.shuffle(lines)

# 4. Calculate Split (90% / 10%)
split_index = int(len(lines) * 0.9)
train_data = lines[:split_index]
test_data = lines[split_index:]

# 5. Save Files
with open(train_output, 'w') as f:
    f.writelines(train_data)

with open(test_output, 'w') as f:
    f.writelines(test_data)

# 6. Report
print("-" * 30)
print(f"SUCCESS!")
print(f"Total Images: {len(lines)}")
print(f"Training Set: {len(train_data)} images -> Saved to {train_output}")
print(f"Testing Set:  {len(test_data)}  images -> Saved to {test_output}")
print("-" * 30)