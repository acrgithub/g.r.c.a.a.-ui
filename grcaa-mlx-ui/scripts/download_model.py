from huggingface_hub import snapshot_download
from pathlib import Path
import os

REPO_ID = os.environ.get("HF_MODEL_REPO", "acroth/llama3-grc-mlx")
TARGET = Path(os.environ.get("MLX_MODEL_PATH", "./models/llama3-grc-mlx")).resolve()

print(f"Downloading {REPO_ID} -> {TARGET}")
snapshot_download(
    repo_id=REPO_ID,
    local_dir=str(TARGET),
    local_dir_use_symlinks=False,  # real files
)
print("Done.")
