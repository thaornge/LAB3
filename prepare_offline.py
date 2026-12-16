"""Download UIT-ViQuAD 2.0 dataset and pretrained model weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GDRIVE_DATA_URL = (
    "https://drive.google.com/drive/folders/12VBfw2wCiKIEf4sidZo93D5TszCzLSlh?usp=sharing"
)

TRANSFORMER_REPOS = {
    "phobert": "vinai/phobert-base-v2",
    "mbert": "bert-base-multilingual-cased",
    "xlmr": "xlm-roberta-base",
    "viclsr": "huynhtin/ViCLSR",
}

LLM_REPOS = {
    "qwen3b": "Qwen/Qwen2.5-3B-Instruct",
    "seallm15b": "SeaLLMs/SeaLLMs-v3-1.5B-Chat",
}

IGNORE_PATTERNS = [
    "*.h5", "*.msgpack", "*.ot", "*.onnx", "*.onnx_data", "*.tflite",
    "rust_model.ot", "flax_model*", "tf_model*",
]


def inspect_data(data_dir: Path) -> None:
    files = sorted(data_dir.rglob("*.json"))
    if not files:
        print(f"[WARN] No JSON files found in {data_dir}")
        return
    print("\nDataset summary:")
    for f in files:
        raw = json.load(open(f, encoding="utf-8"))
        data = raw.get("data", raw if isinstance(raw, list) else [])
        if data and "paragraphs" in data[0]:
            qas = [qa for a in data for p in a.get("paragraphs", []) for qa in p.get("qas", [])]
            no_ans = sum(1 for qa in qas if not qa.get("answers"))
            fmt = "nested-squad"
        else:
            qas = data
            no_ans = sum(1 for r in qas if not (r.get("answers") or {}).get("text"))
            fmt = "flat-hf"
        rel = f.relative_to(data_dir)
        print(f"  - {rel} ({fmt}): {len(qas)} QAs (answerable={len(qas)-no_ans}, no-ans={no_ans})")


def main() -> None:
    ap = argparse.ArgumentParser("Prepare dataset & models for offline Kaggle/local runs.")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--skip-models", action="store_true")
    args = ap.parse_args()

    if not args.skip_data:
        import gdown
        args.data_dir.mkdir(parents=True, exist_ok=True)
        gdown.download_folder(url=GDRIVE_DATA_URL, output=str(args.data_dir), quiet=False, use_cookies=False)
    inspect_data(args.data_dir)

    if not args.skip_models:
        from huggingface_hub import snapshot_download

        all_repos = {**TRANSFORMER_REPOS, **LLM_REPOS}
        for key, repo_id in all_repos.items():
            target = args.models_dir / key
            target.mkdir(parents=True, exist_ok=True)
            print(f"\n>>> Downloading [{key}] {repo_id} -> {target}")
            snapshot_download(repo_id=repo_id, local_dir=str(target), ignore_patterns=IGNORE_PATTERNS)
        print(f"\nDone! All 6 models saved under: {args.models_dir.resolve()}")


if __name__ == "__main__":
    main()
