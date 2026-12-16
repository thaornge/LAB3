"""Print & save the Lab 3 EM / F1 summary table from outputs/**/summary.json."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def summarize(outputs_dir: Path, split: str) -> str:
    rows = []
    for p in sorted(outputs_dir.rglob("summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        m = d.get("splits", {}).get(split)
        if not m:
            continue
        rows.append(
            {
                "method": d["method"],
                "model": d["model"],
                "EM": round(float(m["exact"]), 2),
                "F1": round(float(m["f1"]), 2),
                "HasAns_F1": round(float(m.get("HasAns_f1", 0.0)), 2),
                "NoAns_F1": round(float(m.get("NoAns_f1", 0.0)), 2),
            }
        )
    rows.sort(key=lambda r: (0 if r["method"] == "Fine-tuning" else 1, r["model"]))
    if not rows:
        return f"No results found for split '{split}' in {outputs_dir}"

    lines = [
        "| Phương pháp | Mô hình | EM (%) | F1 (%) | HasAns F1 | NoAns F1 |",
        "|---|---|---:|---:|---:|---:|",
        *[f"| {r['method']} | {r['model']} | {r['EM']:.2f} | {r['F1']:.2f} | {r['HasAns_F1']:.2f} | {r['NoAns_F1']:.2f} |" for r in rows],
    ]
    md = "\n".join(lines)
    (outputs_dir / f"results_{split}.md").write_text(md + "\n", encoding="utf-8")
    with (outputs_dir / f"results_{split}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return md


def main() -> None:
    ap = argparse.ArgumentParser("Summarize Lab 3 results.")
    ap.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--split", default="private_test", choices=["dev", "private_test"])
    args = ap.parse_args()
    print(summarize(args.outputs_dir, args.split))


if __name__ == "__main__":
    main()
