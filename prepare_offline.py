"""Download pretrained weights for the 4 Transformer models and 2 LLMs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

MODELS = {
    "phobert": "vinai/phobert-base-v2",
    "mbert": "google-bert/bert-base-multilingual-cased",
    "xlmr": "FacebookAI/xlm-roberta-base",
    "viclsr": "huynhtin/ViCLSR",
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "seallm15b": "SeaLLMs/SeaLLMs-v3-1.5B-Chat",
}

IGNORE_PATTERNS = [
    "*.h5", "*.msgpack", "*.ot", "*.onnx", "*.onnx_data", "*.tflite",
    "rust_model.ot", "flax_model*", "tf_model*", ".gitattributes",
    "optimizer.pt", "scheduler.pt", "rng_state*.pth", "trainer_state.json", "training_args.bin",
]


def main() -> None:
    ap = argparse.ArgumentParser("Download pretrained model weights.")
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--hf-token", type=str, default=None)
    args = ap.parse_args()

    token = args.hf_token or os.getenv("HF_TOKEN") or None
    for key, repo_id in MODELS.items():
        target = args.models_dir / key
        target.mkdir(parents=True, exist_ok=True)
        print(f"\n>>> Downloading [{key}] {repo_id} -> {target}")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            ignore_patterns=IGNORE_PATTERNS,
            token=token,
        )

    print(f"\nSaved all {len(MODELS)} models to: {args.models_dir.resolve()}")


if __name__ == "__main__":
    main()
