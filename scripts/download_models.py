"""Download Hugging Face Transformer (and optional LLM) weights locally for offline GPU runs.

Run this script ONCE in an environment with Internet ON (e.g. Kaggle CPU Prep Notebook),
then attach the output folder to an offline GPU notebook (e.g. Kaggle RTX PRO 6000).
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download

# Skip redundant non-PyTorch weights to keep bundle size small (<5 GB for all 4 QA models)
IGNORE_PATTERNS = [
    "*.h5",
    "*.msgpack",
    "*.ot",
    "*.onnx",
    "*.onnx_data",
    "*.tflite",
    "rust_model.ot",
    "flax_model*",
    "tf_model*",
]


def download_repo(repo_id: str, target_dir: Path, token: str | None = None) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n>>> Downloading {repo_id} -> {target_dir}")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        ignore_patterns=IGNORE_PATTERNS,
        token=token,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-download models for offline Kaggle/local execution."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models.yaml"),
        help="Path to configs/models.yaml.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("offline_models"),
        help="Destination root directory for downloaded models.",
    )
    parser.add_argument(
        "--transformers",
        nargs="*",
        default=["mbert", "xlmr", "phobert", "viclsr"],
        help="Transformer preset keys to download (default: mbert xlmr phobert viclsr).",
    )
    parser.add_argument(
        "--llms",
        nargs="*",
        default=[],
        help="Optional HF LLM repo IDs to download (e.g. Qwen/Qwen2.5-3B-Instruct). "
        "On Kaggle you can also attach LLMs directly via '+ Add Input -> Models' to save disk.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Optional Hugging Face token for gated models (or set HF_TOKEN env var).",
    )
    args = parser.parse_args()

    token = args.hf_token or os.getenv("HF_TOKEN")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    presets = cfg.get("transformer_models", {})

    for key in args.transformers:
        if key not in presets:
            raise ValueError(f"Unknown transformer key '{key}'. Available: {list(presets.keys())}")
        repo_id = presets[key]["model_name_or_path"]
        download_repo(repo_id, args.output_dir / "transformers" / key, token=token)

    for repo_id in args.llms:
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", repo_id).strip("_")
        download_repo(repo_id, args.output_dir / "llms" / slug, token=token)

    print(f"\nAll requested models downloaded to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
