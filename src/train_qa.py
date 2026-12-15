"""Fine-tune and evaluate Transformer QA models on UIT-ViQuAD 2.0.

Supported preset models (defined in configs/models.yaml):
  - mbert   : bert-base-multilingual-cased
  - xlmr    : xlm-roberta-base
  - phobert : vinai/phobert-base-v2
  - viclsr  : huynhtin/ViCLSR
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from transformers import (
    AutoConfig,
    AutoModelForQuestionAnswering,
    AutoTokenizer,
    DefaultDataCollator,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.data_utils import (
    has_ground_truth_answers,
    load_squad_examples,
    load_squad_raw,
    prepare_train_features,
    prepare_validation_features,
    resolve_split_file,
)
from src.postprocess import postprocess_qa_predictions


def _load_evaluator():
    eval_path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate-v2.0.py"
    spec = importlib.util.spec_from_file_location("squad_eval_v2", eval_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Transformer models (mBERT, XLM-R, PhoBERT, ViCLSR) on UIT-ViQuAD 2.0."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model key from configs/models.yaml (mbert, xlmr, phobert, viclsr) or a HF model path.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/models.yaml"),
        help="Path to models YAML config (default: configs/models.yaml).",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-file", type=str, default=None)
    parser.add_argument("--dev-file", type=str, default=None)
    parser.add_argument("--test-file", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)

    # Optional overrides
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--doc-stride", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--eval-only", action="store_true", help="Skip training and only evaluate.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for --eval-only.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Local directory containing pre-downloaded model folders (<models-dir>/<model_key>) for offline runs.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force Hugging Face offline mode (local_files_only=True, no network requests).",
    )
    parser.add_argument(
        "--gpu-profile",
        type=str,
        default=None,
        choices=["rtx6000"],
        help="Optional high-VRAM GPU profile from configs/models.yaml (e.g. rtx6000 for 96GB VRAM).",
    )
    parser.add_argument("--no-fp16", action="store_true", help="Disable FP16 mixed precision.")
    parser.add_argument("--no-bf16", action="store_true", help="Disable BF16 mixed precision.")
    return parser.parse_args()


def evaluate_split(
    trainer: Trainer,
    tokenizer: Any,
    split_name: str,
    split_path: Path,
    max_length: int,
    doc_stride: int,
    n_best_size: int,
    max_answer_length: int,
    null_thresh: float,
    output_dir: Path,
    max_samples: int | None = None,
) -> tuple[dict[str, Any] | None, float]:
    examples = load_squad_examples(split_path)
    raw_data = load_squad_raw(split_path)
    if max_samples is not None:
        examples = examples[:max_samples]

    ds = Dataset.from_list(examples)
    features = ds.map(
        lambda batch: prepare_validation_features(
            batch, tokenizer=tokenizer, max_length=max_length, doc_stride=doc_stride
        ),
        batched=True,
        remove_columns=ds.column_names,
        desc=f"Tokenizing {split_name}",
    )

    predict_features = features.remove_columns(["example_id", "offset_mapping"])
    raw_preds = trainer.predict(predict_features)

    if not trainer.is_world_process_zero():
        return None, null_thresh

    preds, null_odds = postprocess_qa_predictions(
        examples=examples,
        features=features,
        raw_predictions=raw_preds.predictions,
        cls_token_id=tokenizer.cls_token_id,
        version_2_with_negative=True,
        n_best_size=n_best_size,
        max_answer_length=max_answer_length,
        null_score_diff_threshold=null_thresh,
    )

    pred_file = output_dir / f"predictions_{split_name}.json"
    odds_file = output_dir / f"na_probs_{split_name}.json"
    pred_file.write_text(json.dumps(preds, ensure_ascii=False, indent=2), encoding="utf-8")
    odds_file.write_text(json.dumps(null_odds, ensure_ascii=False, indent=2), encoding="utf-8")

    if not has_ground_truth_answers(raw_data):
        print(f"[{split_name}] No ground-truth answers found; saved predictions to {pred_file}")
        return None, null_thresh

    # If max_samples truncated the split, filter raw_data to match evaluated IDs
    eval_ids = set(preds.keys())
    filtered_raw = []
    for art in raw_data:
        new_paras = []
        for para in art.get("paragraphs", []):
            new_qas = [qa for qa in para.get("qas", []) if str(qa["id"]) in eval_ids]
            if new_qas:
                new_paras.append({"context": para["context"], "qas": new_qas})
        if new_paras:
            filtered_raw.append({"title": art.get("title", ""), "paragraphs": new_paras})

    evaluator = _load_evaluator()
    metrics = evaluator.evaluate_predictions(
        dataset=filtered_raw,
        preds=preds,
        na_probs=null_odds,
        na_prob_thresh=null_thresh,
    )

    eval_file = output_dir / f"eval_{split_name}.json"
    eval_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[{split_name}] Evaluation metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    best_thresh = float(metrics.get("best_f1_thresh", null_thresh))
    return dict(metrics), best_thresh


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    defaults = cfg.get("training_defaults", {})
    presets = cfg.get("transformer_models", {})

    if args.model in presets:
        model_cfg = {**defaults, **presets[args.model]}
        if args.gpu_profile:
            profile_overrides = cfg.get("gpu_profiles", {}).get(args.gpu_profile, {}).get(args.model, {})
            model_cfg.update(profile_overrides)
        run_key = args.model
        display_name = model_cfg.get("display_name", args.model)
        model_name = args.checkpoint or model_cfg["model_name_or_path"]
        if args.models_dir and not args.checkpoint:
            local_candidate = args.models_dir / run_key
            if local_candidate.exists():
                model_name = str(local_candidate)
            else:
                raise FileNotFoundError(
                    f"Offline model folder not found: {local_candidate}. "
                    "Make sure you attached the offline bundle prepared with scripts/download_models.py."
                )
    else:
        model_cfg = dict(defaults)
        run_key = Path(args.model).name
        display_name = args.model
        model_name = args.checkpoint or args.model

    if args.offline or (args.models_dir is not None and Path(model_name).exists()):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    local_only = bool(args.offline)

    # Apply CLI overrides
    max_length = args.max_length or int(model_cfg.get("max_length", 384))
    doc_stride = args.doc_stride or int(model_cfg.get("doc_stride", 128))
    epochs = args.epochs or float(model_cfg.get("num_train_epochs", 3))
    train_bs = args.batch_size or int(model_cfg.get("per_device_train_batch_size", 16))
    eval_bs = args.eval_batch_size or int(model_cfg.get("per_device_eval_batch_size", 32))
    grad_accum = args.grad_accum or int(model_cfg.get("gradient_accumulation_steps", 1))
    lr = args.lr or float(model_cfg.get("learning_rate", 3e-5))
    seed = args.seed or int(model_cfg.get("seed", 42))
    n_best_size = int(model_cfg.get("n_best_size", 20))
    max_answer_length = int(model_cfg.get("max_answer_length", 50))
    null_thresh = float(model_cfg.get("null_score_diff_threshold", 0.0))
    grad_ckpt = bool(model_cfg.get("gradient_checkpointing", False))

    use_cuda = torch.cuda.is_available()
    bf16_supported = use_cuda and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    use_bf16 = bf16_supported and not args.no_bf16
    use_fp16 = (not use_bf16) and bool(model_cfg.get("fp16", True)) and use_cuda and not args.no_fp16

    output_dir = args.output_dir or (Path("outputs") / "finetune" / run_key)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    print(f"=== Fine-tuning QA Model: {display_name} ({model_name}) ===")
    print(
        f"Device: {'CUDA - ' + torch.cuda.get_device_name(0) if use_cuda else 'CPU'} | "
        f"bf16={use_bf16} | fp16={use_fp16} | offline={local_only}"
    )
    print(
        f"max_length={max_length}, doc_stride={doc_stride}, lr={lr}, "
        f"batch={train_bs}x{grad_accum}, grad_ckpt={grad_ckpt}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=local_only)
    config = AutoConfig.from_pretrained(model_name, local_files_only=local_only)
    model = AutoModelForQuestionAnswering.from_pretrained(
        model_name, config=config, local_files_only=local_only
    )

    train_dataset = None
    if not args.eval_only:
        train_path = resolve_split_file(args.data_dir, "train", args.train_file)
        train_examples = load_squad_examples(train_path)
        if args.max_train_samples is not None:
            train_examples = train_examples[: args.max_train_samples]
        raw_train_ds = Dataset.from_list(train_examples)
        train_dataset = raw_train_ds.map(
            lambda batch: prepare_train_features(
                batch, tokenizer=tokenizer, max_length=max_length, doc_stride=doc_stride
            ),
            batched=True,
            remove_columns=raw_train_ds.column_names,
            desc="Tokenizing train",
        )

    extra_training_kwargs: dict[str, Any] = {}
    if grad_ckpt:
        extra_training_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        learning_rate=lr,
        weight_decay=float(model_cfg.get("weight_decay", 0.01)),
        warmup_ratio=float(model_cfg.get("warmup_ratio", 0.1)),
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=eval_bs,
        gradient_accumulation_steps=grad_accum,
        gradient_checkpointing=grad_ckpt,
        ddp_find_unused_parameters=False,
        bf16=use_bf16,
        fp16=use_fp16,
        logging_steps=int(model_cfg.get("logging_steps", 100)),
        save_strategy="epoch",
        save_total_limit=int(model_cfg.get("save_total_limit", 2)),
        seed=seed,
        report_to="none",
        remove_unused_columns=True,
        **extra_training_kwargs,
    )

    trainer_params = inspect.signature(Trainer.__init__).parameters
    tok_kwarg = (
        {"processing_class": tokenizer}
        if "processing_class" in trainer_params
        else {"tokenizer": tokenizer}
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=DefaultDataCollator(),
        **tok_kwarg,
    )

    if not args.eval_only:
        trainer.train()
        if trainer.is_world_process_zero():
            best_dir = output_dir / "model_final"
            trainer.save_model(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))
            print(f"Saved fine-tuned model to: {best_dir}")

    summary: dict[str, Any] = {
        "method": "Fine-tuning",
        "model_key": run_key,
        "display_name": display_name,
        "model_name_or_path": model_name,
        "splits": {},
    }

    # Evaluate on dev split and find optimal no-answer threshold
    dev_thresh = null_thresh
    try:
        dev_path = resolve_split_file(args.data_dir, "dev", args.dev_file)
        dev_metrics, dev_thresh = evaluate_split(
            trainer=trainer,
            tokenizer=tokenizer,
            split_name="dev",
            split_path=dev_path,
            max_length=max_length,
            doc_stride=doc_stride,
            n_best_size=n_best_size,
            max_answer_length=max_answer_length,
            null_thresh=null_thresh,
            output_dir=output_dir,
            max_samples=args.max_eval_samples,
        )
        if dev_metrics is not None:
            summary["splits"]["dev"] = dev_metrics
            summary["tuned_null_thresh_from_dev"] = dev_thresh
    except FileNotFoundError as exc:
        print(f"[INFO] Skipping dev evaluation: {exc}")

    # Evaluate on private_test split using threshold tuned on dev
    try:
        test_path = resolve_split_file(args.data_dir, "private_test", args.test_file)
        test_metrics, _ = evaluate_split(
            trainer=trainer,
            tokenizer=tokenizer,
            split_name="private_test",
            split_path=test_path,
            max_length=max_length,
            doc_stride=doc_stride,
            n_best_size=n_best_size,
            max_answer_length=max_answer_length,
            null_thresh=dev_thresh,
            output_dir=output_dir,
            max_samples=args.max_eval_samples,
        )
        if test_metrics is not None:
            summary["splits"]["private_test"] = test_metrics
    except FileNotFoundError as exc:
        print(f"[INFO] Skipping private_test evaluation: {exc}")

    if trainer.is_world_process_zero():
        summary_file = output_dir / "summary.json"
        summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved run summary to: {summary_file}")


if __name__ == "__main__":
    main()
