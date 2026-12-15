"""Aggregate Fine-tuning and Prompting evaluation results into the Lab 3 report table."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def collect_summaries(outputs_dir: Path) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for path in sorted(outputs_dir.rglob("summary.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["_path"] = str(path)
            summaries.append(data)
        except Exception as exc:
            print(f"[WARN] Skipping {path}: {exc}")
    return summaries


def build_rows(summaries: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in summaries:
        metrics = item.get("splits", {}).get(split)
        if not metrics:
            continue
        rows.append(
            {
                "method": item.get("method", "Unknown"),
                "model": item.get("display_name", item.get("model_key", "Unknown")),
                "em": round(float(metrics.get("exact", 0.0)), 2),
                "f1": round(float(metrics.get("f1", 0.0)), 2),
                "has_ans_em": round(float(metrics.get("HasAns_exact", 0.0)), 2),
                "has_ans_f1": round(float(metrics.get("HasAns_f1", 0.0)), 2),
                "no_ans_em": round(float(metrics.get("NoAns_exact", 0.0)), 2),
                "no_ans_f1": round(float(metrics.get("NoAns_f1", 0.0)), 2),
                "total": int(metrics.get("total", 0)),
            }
        )
    # Sort: Fine-tuning first, then Prompting
    order = {"Fine-tuning": 0, "Prompting": 1}
    rows.sort(key=lambda r: (order.get(r["method"], 99), r["model"]))
    return rows


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Phương pháp | Mô hình | EM (%) | F1 (%) | HasAns EM | HasAns F1 | NoAns EM | NoAns F1 |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['model']} | {r['em']:.2f} | {r['f1']:.2f} | "
            f"{r['has_ans_em']:.2f} | {r['has_ans_f1']:.2f} | {r['no_ans_em']:.2f} | {r['no_ans_f1']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize Lab 3 QA results into Markdown and CSV tables."
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--split", type=str, default="private_test", choices=["dev", "private_test"])
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    summaries = collect_summaries(args.outputs_dir)
    rows = build_rows(summaries, args.split)
    if not rows:
        print(f"No evaluation results found for split '{args.split}' under {args.outputs_dir}.")
        return

    md = format_markdown_table(rows)
    print(f"\n=== Lab 3 Summary Table ({args.split}) ===\n")
    print(md)

    out_md = args.out_md or (args.outputs_dir / f"results_{args.split}.md")
    out_md.write_text(md + "\n", encoding="utf-8")
    print(f"\nSaved Markdown table to: {out_md}")

    out_csv = args.out_csv or (args.outputs_dir / f"results_{args.split}.csv")
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved CSV table to: {out_csv}")


if __name__ == "__main__":
    main()
