"""Zero-shot and few-shot prompting for Qwen2.5-3B-Instruct and SeaLLMs-v3-1.5B-Chat."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path

from tqdm import tqdm

from train_qa import filter_gold, load_evaluator, load_flat, load_ground_truth, resolve_data_file

LLMS = {
    "qwen3b": {"name": "Qwen2.5-3B-Instruct", "repo": "Qwen/Qwen2.5-3B-Instruct"},
    "seallm15b": {"name": "SeaLLMs-v3-1.5B-Chat", "repo": "SeaLLMs/SeaLLMs-v3-1.5B-Chat"},
}

NO_ANS = "KHÔNG THỂ TRẢ LỜI"
SYS_PROMPT = (
    "Bạn là hệ thống Trả lời câu hỏi trích xuất (UIT-ViQuAD 2.0).\n"
    "Chỉ trích xuất ĐÚNG cụm từ ngắn gọn nguyên văn từ Đoạn văn làm câu trả lời, không giải thích.\n"
    f"Nếu Đoạn văn không chứa câu trả lời, chỉ trả lời đúng: {NO_ANS}"
)


def pick_few_shots(train_ex: list[dict], k: int = 4, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    ans = [e for e in train_ex if e["answers"]["text"] and len(e["context"]) <= 800] or [e for e in train_ex if e["answers"]["text"]]
    no_ans = [e for e in train_ex if not e["answers"]["text"] and len(e["context"]) <= 800] or [e for e in train_ex if not e["answers"]["text"]]
    n_no = min(len(no_ans), max(1, k // 3)) if no_ans else 0
    demos = rng.sample(ans, min(len(ans), k - n_no)) + rng.sample(no_ans, n_no)
    rng.shuffle(demos)
    return demos


def make_prompt(ctx: str, q: str, demos: list[dict]) -> str:
    parts = []
    for i, d in enumerate(demos, 1):
        a = d["answers"]["text"][0] if d["answers"]["text"] else NO_ANS
        parts.append(f"Ví dụ {i}:\nĐoạn văn: {d['context']}\nCâu hỏi: {d['question']}\nTrả lời: {a}")
    parts.append(f"Đoạn văn: {ctx}\nCâu hỏi: {q}\nTrả lời:")
    return "\n\n".join(parts)


def clean_output(text: str) -> str:
    line = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    line = re.sub(r"^(trả lời|câu trả lời|đáp án|answer)\s*[:\-]\s*", "", line, flags=re.I).strip(' "\'`“”')
    low = line.lower()
    for pat in (NO_ANS.lower(), "khong the tra loi", "không có câu trả lời", "không có thông tin", "không được đề cập", "unanswerable", "no answer"):
        if pat in low:
            return ""
    return line


def run_llm(key: str, modes: list[str], args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = LLMS[key]
    model_path = str(args.models_dir / key) if (args.models_dir and (args.models_dir / key).exists()) else cfg["repo"]
    if args.offline or Path(model_path).exists():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    print(f"\n=== Loading LLM [{cfg['name']}] from {model_path} ===")
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=args.offline)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else (torch.float16 if torch.cuda.is_available() else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        local_files_only=args.offline,
    ).eval()

    eval_rel = "dev/dev.json" if args.split == "dev" else "test/Private_Test_ref.json"
    eval_ex = load_flat(resolve_data_file(args.data_dir, eval_rel))
    gold_raw = load_ground_truth(args.data_dir, args.split)
    if args.split == "private_test":
        gt_ids = {str(qa["id"]) for a in gold_raw for p in a["paragraphs"] for qa in p["qas"]}
        eval_ex = [e for e in eval_ex if e["id"] in gt_ids]
    if args.max_samples:
        eval_ex = eval_ex[: args.max_samples]
    demos = pick_few_shots(load_flat(resolve_data_file(args.data_dir, "train/train.json")), args.shots, args.seed) if "few-shot" in modes else []
    evaluator = load_evaluator()

    for mode in modes:
        cur_demos = demos if mode == "few-shot" else []
        out_dir = args.output_dir / "prompting" / f"{key}_{mode}"
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_file = out_dir / f"predictions_{args.split}.json"
        preds: dict[str, str] = json.loads(pred_file.read_text(encoding="utf-8")) if pred_file.exists() else {}
        pending = [e for e in eval_ex if e["id"] not in preds]

        vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if torch.cuda.is_available() else 0.0
        base_bs = args.batch_size or (32 if vram_gb >= 40.0 else (8 if torch.cuda.is_available() else 2))
        bs = max(1, base_bs // 2) if (mode == "few-shot" and base_bs > 1) else base_bs
        print(f"--- [{cfg['name']} | {mode}] {len(pending)}/{len(eval_ex)} samples | bs={bs} ---")

        for s in tqdm(range(0, len(pending), bs), desc=f"{key}_{mode}"):
            chunk = pending[s : s + bs]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": make_prompt(e["context"], e["question"], cur_demos)}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for e in chunk
            ]
            inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_input_len).to(model.device)
            in_len = inp["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
            for e, row in zip(chunk, out):
                preds[e["id"]] = clean_output(tok.decode(row[in_len:], skip_special_tokens=True))
            if (s // bs) % 10 == 0:
                pred_file.write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")

        pred_file.write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")

        summary = {"method": "Prompting", "model": f"{cfg['name']} ({mode})", "splits": {}}
        m = evaluator.evaluate_predictions(filter_gold(gold_raw, set(preds.keys())), preds)
        summary["splits"][args.split] = m
        (out_dir / f"eval_{args.split}.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{cfg['name']} | {mode} | {args.split}] EM={m['exact']:.2f} | F1={m['f1']:.2f} (n={m['total']})")
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser("Zero-shot & Few-shot prompting with 2 tiny LLMs.")
    ap.add_argument("--model", default="all", choices=["all", *LLMS.keys()])
    ap.add_argument("--mode", default="both", choices=["zero-shot", "few-shot", "both"])
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--split", default="private_test", choices=["dev", "private_test"])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--batch-size", type=int, default=None, help="Optional override (auto-selected by GPU VRAM).")
    ap.add_argument("--max-input-len", type=int, default=2048)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    keys = list(LLMS.keys()) if args.model == "all" else [args.model]
    modes = ["zero-shot", "few-shot"] if args.mode == "both" else [args.mode]
    for k in keys:
        run_llm(k, modes, args)


if __name__ == "__main__":
    main()
