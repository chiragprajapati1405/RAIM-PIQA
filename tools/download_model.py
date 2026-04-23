from huggingface_hub import snapshot_download
import os

# Configuration
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
LOCAL_DIR = "model_weights/Qwen3-VL-8B-Instruct"

print(f"Starting download of {MODEL_ID}...")
print(f"Saving to: {os.path.abspath(LOCAL_DIR)}")

# Download
snapshot_download(
    repo_id=MODEL_ID,
    local_dir=LOCAL_DIR,
    # Exclude huge redundant files to save disk space
    ignore_patterns=["*.bin", "*.pth", "*.pt", "*.msgpack", "*.h5"],
    resume_download=True
)

print("\nSUCCESS! Model downloaded.")
