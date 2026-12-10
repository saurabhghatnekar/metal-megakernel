#!/usr/bin/env python3
import os
import sys

# Disable Xet CAS client (cas-server.xethub.hf.co intermittently drops); use reliable HTTPS CDN with resume.
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

from huggingface_hub import snapshot_download

from pathlib import Path
local_dir = str(Path(__file__).resolve().parent.parent / "models" / "OLMoE-1B-7B")
print(f"Downloading allenai/OLMoE-1B-7B-0125-Instruct -> {local_dir} (HF_HUB_DISABLE_XET=1)", flush=True)
snapshot_download(
    repo_id="allenai/OLMoE-1B-7B-0125-Instruct",
    local_dir=local_dir,
    allow_patterns=["*.safetensors", "*.json"],
    max_workers=3,
)
print("Download complete!", flush=True)
