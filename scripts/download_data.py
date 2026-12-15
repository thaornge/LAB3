"""Download and inspect the UIT-ViQuAD 2.0 dataset from the Lab 3 Google Drive folder."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_GDRIVE_URL = (
    "https://drive.google.com/drive/folders/12VBfw2wCiKIEf4sidZo93D5TszCzLSlh?usp=sharing"
)


def inspect_squad_file(path: Path) -> None:
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    data = raw.get("data", raw if isinstance(raw, list) else [])
    num_articles = len(data)
    num_paragraphs = 0
    num_qas = 0
    num_impossible = 0
    num_with_answers = 0

    for article in data:
        for para in article.get("paragraphs", []):
            num_paragraphs += 1
            for qa in para.get("qas", []):
                num_qas += 1
                is_imp = qa.get("is_impossible", False)
                answers = qa.get("answers", [])
                if is_imp or not answers:
                    num_impossible += 1
                if answers:
                    num_with_answers += 1

    print(
        f"  - {path.name}: {num_articles} articles | {num_paragraphs} paragraphs | "
        f"{num_qas} QAs (answerable={num_with_answers}, unanswerable/no-ans={num_impossible})"
    )


def download_folder(url: str, output_dir: Path) -> None:
    try:
        import gdown
    except ImportError:
        print(
            "[ERROR] Missing `gdown`. Install dependencies first:\n"
            "  pip install -r requirements.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset folder into: {output_dir.resolve()}")
    gdown.download_folder(url=url, output=str(output_dir), quiet=False, use_cookies=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and inspect UIT-ViQuAD 2.0 files for DS310 Lab 3."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_GDRIVE_URL,
        help="Google Drive folder URL containing train/dev/private_test JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Directory to store downloaded JSON files (default: data).",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Skip downloading and only inspect JSON files already in --output-dir.",
    )
    args = parser.parse_args()

    if not args.inspect_only:
        download_folder(args.url, args.output_dir)

    json_files = sorted(args.output_dir.rglob("*.json"))
    if not json_files:
        print(
            f"[WARN] No .json files found under {args.output_dir.resolve()}.\n"
            "If Google Drive blocked automated downloads, download manually from:\n"
            f"  {args.url}\n"
            f"and place the JSON files inside {args.output_dir.resolve()}."
        )
        return

    print("\nDataset summary:")
    for jf in json_files:
        try:
            inspect_squad_file(jf)
        except Exception as exc:
            print(f"  - {jf.name}: failed to parse ({exc})")


if __name__ == "__main__":
    main()
