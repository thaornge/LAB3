"""Fine-tuning and SQuAD 2.0 evaluation for PhoBERT, mBERT, XLM-R, and ViCLSR."""

from __future__ import annotations

import argparse
import collections
import importlib.util
import inspect
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np

MODELS: dict[str, dict[str, Any]] = {
    "phobert": {
        "name": "PhoBERT",
        "repo": "vinai/phobert-base-v2",
        "max_len": 256,
        "stride": 64,
        "lr": 3e-5,
        "bs": 16,
        "accum": 1,
        "ckpt": False,
        "bs_high_vram": 32,
    },
    "mbert": {
        "name": "mBERT",
        "repo": "google-bert/bert-base-multilingual-cased",
        "max_len": 384,
        "stride": 128,
        "lr": 3e-5,
        "bs": 16,
        "accum": 1,
        "ckpt": False,
        "bs_high_vram": 32,
    },
    "xlmr": {
        "name": "XLM-R",
        "repo": "FacebookAI/xlm-roberta-base",
        "max_len": 384,
        "stride": 128,
        "lr": 2e-5,
        "bs": 16,
        "accum": 1,
        "ckpt": False,
        "bs_high_vram": 32,
    },
    "viclsr": {
        "name": "ViCLSR",
        "repo": "huynhtin/ViCLSR",
        "max_len": 384,
        "stride": 128,
        "lr": 1.5e-5,
        "bs": 4,
        "accum": 4,
        "ckpt": True,
        "bs_high_vram": 16,
    },
}


def load_evaluator():
    path = Path(__file__).resolve().parent / "evaluate-v2.0.py"
    spec = importlib.util.spec_from_file_location("eval_v2", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_data_file(data_dir: Path, rel_path: str) -> Path:
    direct = data_dir / rel_path
    if direct.exists():
        return direct
    matches = sorted(data_dir.rglob(Path(rel_path).name))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Missing {rel_path} under {data_dir}")


def load_flat(path: Path) -> list[dict]:
    """Load flat HF JSON (train/train.json, dev/dev.json, test/Private_Test_ref.json)."""
    rows = json.load(open(path, encoding="utf-8"))["data"]
    return [
        {
            "id": str(r["id"]),
            "context": r["context"],
            "question": r["question"],
            "answers": {
                "text": list((r.get("answers") or {}).get("text") or []),
                "answer_start": [int(x) for x in ((r.get("answers") or {}).get("answer_start") or [])],
            },
        }
        for r in rows
    ]


def load_ground_truth(data_dir: Path, split: str) -> list[dict]:
    """Load ground truth for dev (dev/dev.json) or private_test (test/ground_truth_private_test.json)."""
    rel = "dev/dev.json" if split == "dev" else "test/ground_truth_private_test.json"
    return json.load(open(resolve_data_file(data_dir, rel), encoding="utf-8"))["data"]


def filter_gold(gold_data: list[dict], keep_ids: set[str]) -> list[dict]:
    if not gold_data:
        return []
    if "paragraphs" in gold_data[0]:
        return [
            {
                "title": a.get("title", ""),
                "paragraphs": [
                    {"context": p["context"], "qas": [q for q in p["qas"] if str(q["id"]) in keep_ids]}
                    for p in a["paragraphs"]
                ],
            }
            for a in gold_data
        ]
    return [r for r in gold_data if str(r["id"]) in keep_ids]


def slow_offsets(text: str, tokens: list[str], unk: str | None) -> list[tuple[int, int]]:
    """Map PhoBERT BPE tokens (`@@`) back to exact character spans in context."""
    offsets, cur, n, low, prev_cont = [], 0, len(text), text.lower(), False
    for tok in tokens:
        if tok == unk:
            while cur < n and text[cur].isspace():
                cur += 1
            s = cur
            while cur < n and not text[cur].isspace():
                cur += 1
            offsets.append((s, cur))
            prev_cont = False
            continue
        cont = tok.endswith("@@")
        clean = tok[:-2] if cont else tok
        if clean.startswith("##"):
            clean, prev_cont = clean[2:], True
        elif clean.startswith("▁"):
            clean, prev_cont = clean[1:], False
        if not clean:
            offsets.append((cur, cur))
            prev_cont = cont
            continue
        if not prev_cont:
            while cur < n and text[cur].isspace():
                cur += 1
        win = min(n, cur + max(32, len(clean) * 4))
        idx = text.find(clean, cur, win)
        if idx == -1:
            idx = low.find(clean.lower(), cur, win)
        if idx == -1 and "_" in clean:
            sp = clean.replace("_", " ")
            idx = text.find(sp, cur, min(n, cur + max(32, len(sp) * 4)))
            if idx != -1:
                clean = sp
        start = idx if idx != -1 else cur
        end = min(n, start + len(clean))
        offsets.append((start, end))
        cur, prev_cont = end, cont
    return offsets


def encode_slow(batch: dict, tok: Any, max_len: int, stride: int, train: bool) -> dict:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    cls_id = tok.cls_token_id if tok.cls_token_id is not None else 0
    dummy = tok.build_inputs_with_special_tokens([11], [22])
    q_off = dummy.index(11)
    sep_gap = dummy.index(22) - q_off - 1
    n_spec = tok.num_special_tokens_to_add(pair=True)

    out: dict[str, list] = {"input_ids": [], "attention_mask": []}
    if train:
        out["start_positions"], out["end_positions"] = [], []
    else:
        out["example_id"], out["offset_mapping"] = [], []

    for i in range(len(batch["id"])):
        q_ids = tok.convert_tokens_to_ids(tok.tokenize(batch["question"][i].strip()))[: max(16, max_len // 3)]
        c_toks = tok.tokenize(batch["context"][i])
        c_ids = tok.convert_tokens_to_ids(c_toks)
        c_offs = slow_offsets(batch["context"][i], c_toks, getattr(tok, "unk_token", None))
        max_c = max_len - len(q_ids) - n_spec
        step = max(1, max_c - stride)
        ans = batch["answers"][i]

        for s in range(0, max(1, len(c_ids)), step):
            e = min(len(c_ids), s + max_c)
            ch_ids, ch_offs = c_ids[s:e], c_offs[s:e]
            ids = tok.build_inputs_with_special_tokens(q_ids, ch_ids)
            mask = [1] * len(ids)
            c_start = q_off + len(q_ids) + sep_gap
            pad = max_len - len(ids)
            if pad > 0:
                ids += [pad_id] * pad
                mask += [0] * pad
            cls_idx = ids.index(cls_id) if cls_id in ids else 0
            out["input_ids"].append(ids)
            out["attention_mask"].append(mask)

            if train:
                if not ans["answer_start"] or not ch_offs:
                    out["start_positions"].append(cls_idx)
                    out["end_positions"].append(cls_idx)
                else:
                    sc, ec = ans["answer_start"][0], ans["answer_start"][0] + len(ans["text"][0])
                    if not (ch_offs[0][0] <= sc and ch_offs[-1][1] >= ec):
                        out["start_positions"].append(cls_idx)
                        out["end_positions"].append(cls_idx)
                    else:
                        ts = 0
                        while ts < len(ch_offs) and ch_offs[ts][0] <= sc:
                            ts += 1
                        te = len(ch_offs) - 1
                        while te >= 0 and ch_offs[te][1] >= ec:
                            te -= 1
                        ts, te = max(0, ts - 1), min(len(ch_offs) - 1, te + 1)
                        if ts > te:
                            out["start_positions"].append(cls_idx)
                            out["end_positions"].append(cls_idx)
                        else:
                            out["start_positions"].append(c_start + ts)
                            out["end_positions"].append(c_start + te)
            else:
                omap: list[tuple[int, int] | None] = [None] * max_len
                for k, sp in enumerate(ch_offs):
                    omap[c_start + k] = sp
                out["example_id"].append(batch["id"][i])
                out["offset_mapping"].append(omap)
            if e == len(c_ids):
                break
    return out


def prepare_features(batch: dict, tok: Any, max_len: int, stride: int, train: bool) -> dict:
    if not getattr(tok, "is_fast", False):
        return encode_slow(batch, tok, max_len, stride, train)

    enc = tok(
        [q.lstrip() for q in batch["question"]],
        batch["context"],
        truncation="only_second",
        max_length=max_len,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    sample_map = enc.pop("overflow_to_sample_mapping")

    if not train:
        enc["example_id"] = []
        for i in range(len(enc["input_ids"])):
            seq_ids = enc.sequence_ids(i)
            enc["example_id"].append(batch["id"][sample_map[i]])
            enc["offset_mapping"][i] = [o if seq_ids[k] == 1 else None for k, o in enumerate(enc["offset_mapping"][i])]
        return enc

    offsets_all = enc.pop("offset_mapping")
    enc["start_positions"], enc["end_positions"] = [], []
    for i, offs in enumerate(offsets_all):
        ids = enc["input_ids"][i]
        cls_idx = ids.index(tok.cls_token_id) if tok.cls_token_id in ids else 0
        seq_ids = enc.sequence_ids(i)
        ans = batch["answers"][sample_map[i]]
        if not ans["answer_start"]:
            enc["start_positions"].append(cls_idx)
            enc["end_positions"].append(cls_idx)
            continue
        sc, ec = ans["answer_start"][0], ans["answer_start"][0] + len(ans["text"][0])
        ts = next((k for k, s in enumerate(seq_ids) if s == 1), len(ids))
        te = len(ids) - 1 - next((k for k, s in enumerate(reversed(seq_ids)) if s == 1), len(ids))
        if ts > te or not (offs[ts][0] <= sc and offs[te][1] >= ec):
            enc["start_positions"].append(cls_idx)
            enc["end_positions"].append(cls_idx)
        else:
            ts_min, te_max = ts, te
            while ts <= te_max and offs[ts][0] <= sc:
                ts += 1
            while te >= ts_min and offs[te][1] >= ec:
                te -= 1
            enc["start_positions"].append(max(ts_min, ts - 1))
            enc["end_positions"].append(min(te_max, te + 1))
    return enc


def postprocess(
    examples: list[dict],
    features: Any,
    raw_preds: tuple[np.ndarray, np.ndarray],
    cls_id: int | None,
    null_thresh: float = 0.0,
    n_best: int = 20,
    max_ans_len: int = 50,
) -> tuple[dict[str, str], dict[str, float]]:
    starts, ends = raw_preds
    ex_idx_map = {ex["id"]: i for i, ex in enumerate(examples)}
    by_ex: dict[int, list[int]] = collections.defaultdict(list)
    for fi in range(len(features)):
        by_ex[ex_idx_map[features[fi]["example_id"]]].append(fi)

    preds, na_odds = {}, {}
    for ei, ex in enumerate(examples):
        ctx = ex["context"]
        min_null: float | None = None
        cands = []
        for fi in by_ex[ei]:
            sl, el = starts[fi], ends[fi]
            omap, ids = features[fi]["offset_mapping"], features[fi]["input_ids"]
            cls_i = list(ids).index(cls_id) if (cls_id is not None and cls_id in ids) else 0
            ns = float(sl[cls_i] + el[cls_i])
            min_null = ns if min_null is None else min(min_null, ns)

            for si in np.argsort(sl)[-n_best:]:
                for ej in np.argsort(el)[-n_best:]:
                    if ej < si or (ej - si + 1) > max_ans_len:
                        continue
                    if si >= len(omap) or ej >= len(omap) or omap[si] is None or omap[ej] is None:
                        continue
                    txt = ctx[omap[si][0] : omap[ej][1]].strip()
                    if txt:
                        cands.append((float(sl[si] + el[ej]), txt))

        if not cands:
            preds[ex["id"]], na_odds[ex["id"]] = "", 1e6
        else:
            best_score, best_txt = max(cands, key=lambda x: x[0])
            diff = float((min_null or 0.0) - best_score)
            na_odds[ex["id"]] = diff
            preds[ex["id"]] = "" if diff > null_thresh else best_txt
    return preds, na_odds


def run_model(key: str, args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        DefaultDataCollator,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    cfg = MODELS[key]
    model_path = str(args.models_dir / key) if (args.models_dir and (args.models_dir / key).exists()) else cfg["repo"]
    if args.offline or Path(model_path).exists():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    use_cuda = torch.cuda.is_available()
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if use_cuda else 0.0
    high_vram = vram_gb >= 40.0
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16
    bs = args.batch_size or (cfg["bs_high_vram"] if high_vram else cfg["bs"])
    accum = 1 if (args.batch_size or high_vram) else cfg["accum"]
    grad_ckpt = False if high_vram else cfg["ckpt"]

    out_dir = args.output_dir / "finetune" / key
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    print(f"\n=== [{cfg['name']}] {model_path} | bf16={use_bf16} fp16={use_fp16} bs={bs}x{accum} ===")
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=args.offline)
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_path, local_files_only=args.offline, ignore_mismatched_sizes=True
    )

    train_ex = load_flat(resolve_data_file(args.data_dir, "train/train.json"))
    if args.max_train:
        train_ex = train_ex[: args.max_train]
    train_ds = Dataset.from_list(train_ex).map(
        lambda b: prepare_features(b, tok, cfg["max_len"], cfg["stride"], train=True),
        batched=True,
        remove_columns=list(train_ex[0].keys()),
    )

    extra = {"gradient_checkpointing_kwargs": {"use_reentrant": False}} if grad_ckpt else {}
    total_steps = max(1, int((len(train_ds) / max(1, bs * accum)) * args.epochs))
    warmup_steps = max(1, int(0.1 * total_steps))
    raw_t_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir / "checkpoints"),
        "num_train_epochs": args.epochs,
        "learning_rate": cfg["lr"],
        "weight_decay": 0.01,
        "warmup_steps": warmup_steps,
        "per_device_train_batch_size": bs,
        "per_device_eval_batch_size": bs * 2,
        "gradient_accumulation_steps": accum,
        "gradient_checkpointing": grad_ckpt,
        "ddp_find_unused_parameters": False,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "logging_steps": 100,
        "save_strategy": "no" if not args.keep_checkpoints else "epoch",
        "seed": args.seed,
        "report_to": "none",
        **extra,
    }
    valid_t_params = set(inspect.signature(TrainingArguments.__init__).parameters)
    t_args = TrainingArguments(**{k: v for k, v in raw_t_kwargs.items() if k in valid_t_params})
    tok_kw = {"processing_class": tok} if "processing_class" in inspect.signature(Trainer.__init__).parameters else {"tokenizer": tok}
    trainer = Trainer(model=model, args=t_args, train_dataset=train_ds, data_collator=DefaultDataCollator(), **tok_kw)
    trainer.train()

    evaluator = load_evaluator()
    summary: dict[str, Any] = {"method": "Fine-tuning", "model": cfg["name"], "splits": {}}
    thresh = 0.0

    eval_paths = {
        "dev": resolve_data_file(args.data_dir, "dev/dev.json"),
        "private_test": resolve_data_file(args.data_dir, "test/Private_Test_ref.json"),
    }
    for split, split_path in eval_paths.items():
        exs = load_flat(split_path)
        if args.max_eval:
            exs = exs[: args.max_eval]
        feats = Dataset.from_list(exs).map(
            lambda b: prepare_features(b, tok, cfg["max_len"], cfg["stride"], train=False),
            batched=True,
            remove_columns=list(exs[0].keys()),
        )
        raw_p = trainer.predict(feats.remove_columns(["example_id", "offset_mapping"]))
        if not trainer.is_world_process_zero():
            continue
        preds, odds = postprocess(exs, feats, raw_p.predictions, tok.cls_token_id, null_thresh=thresh)
        (out_dir / f"predictions_{split}.json").write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_dir / f"na_probs_{split}.json").write_text(json.dumps(odds, ensure_ascii=False, indent=2), encoding="utf-8")

        gold = filter_gold(load_ground_truth(args.data_dir, split), set(preds.keys()))
        metrics = evaluator.evaluate_predictions(gold, preds, odds, na_prob_thresh=thresh)
        summary["splits"][split] = metrics
        (out_dir / f"eval_{split}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{cfg['name']} | {split}] EM={metrics['exact']:.2f} | F1={metrics['f1']:.2f} (n={metrics['total']})")
        if split == "dev" and "best_f1_thresh" in metrics:
            thresh = float(metrics["best_f1_thresh"])

    if trainer.is_world_process_zero():
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.keep_checkpoints and (out_dir / "checkpoints").exists():
            shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)

    del model, trainer
    if use_cuda:
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser("Fine-tune Transformer QA models on UIT-ViQuAD 2.0.")
    ap.add_argument("--model", required=True, choices=["all", *MODELS.keys()])
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=None, help="Optional override (auto-selected by GPU VRAM).")
    ap.add_argument("--offline", action="store_true", help="Load models from local disk only.")
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--max-eval", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    keys = list(MODELS.keys()) if args.model == "all" else [args.model]
    failed: list[tuple[str, str]] = []
    for k in keys:
        try:
            run_model(k, args)
        except Exception as exc:
            if len(keys) == 1:
                raise
            import traceback

            traceback.print_exc()
            failed.append((k, repr(exc)))
    if failed:
        print("\n[SUMMARY] Failed models:", failed)


if __name__ == "__main__":
    main()
