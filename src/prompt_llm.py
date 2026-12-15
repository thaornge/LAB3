"""Zero-shot and Few-shot LLM prompting for UIT-ViQuAD 2.0 Question Answering.

Supports three backends so you can freely choose any 2 LLMs:
  1. gemini            - Google Gemini API (`GEMINI_API_KEY`)
  2. openai_compatible - OpenAI / Groq / OpenRouter / Together / vLLM / Ollama
  3. huggingface       - Local Hugging Face causal LM (e.g. Qwen2.5-3B-Instruct on Colab GPU)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

try:
    from dotenv import load_dotenv
except ImportError:  # Offline environments (e.g. Kaggle with Internet OFF)
    def load_dotenv(*_args: Any, **_kwargs: Any) -> bool:
        return False

from src.data_utils import (
    has_ground_truth_answers,
    load_squad_examples,
    load_squad_raw,
    resolve_split_file,
)

NO_ANSWER_MARKER = "KHÔNG THỂ TRẢ LỜI"

SYSTEM_PROMPT = (
    "Bạn là hệ thống Đọc hiểu văn bản và Trả lời câu hỏi (Extractive Question Answering) tiếng Việt "
    "theo chuẩn UIT-ViQuAD 2.0.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng thông tin có trong Đoạn văn được cung cấp.\n"
    "2. Trích xuất CHÍNH XÁC cụm từ ngắn gọn nguyên văn từ Đoạn văn làm câu trả lời.\n"
    "3. KHÔNG giải thích, KHÔNG thêm tiền tố như 'Câu trả lời là:'.\n"
    f"4. Nếu Đoạn văn KHÔNG chứa thông tin để trả lời câu hỏi, hãy trả lời đúng chuỗi: {NO_ANSWER_MARKER}"
)


def _load_evaluator():
    eval_path = Path(__file__).resolve().parent.parent / "scripts" / "evaluate-v2.0.py"
    spec = importlib.util.spec_from_file_location("squad_eval_v2", eval_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_few_shot_examples(
    train_examples: list[dict[str, Any]],
    num_shots: int = 4,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample balanced answerable + unanswerable few-shot demonstrations from train."""
    if num_shots <= 0:
        return []
    rng = random.Random(seed)
    answerable = [ex for ex in train_examples if ex["answers"]["text"]]
    unanswerable = [ex for ex in train_examples if not ex["answers"]["text"]]

    # Prefer concise contexts for few-shot prompts to save tokens
    answerable_short = [ex for ex in answerable if len(ex["context"]) <= 900] or answerable
    unanswerable_short = [ex for ex in unanswerable if len(ex["context"]) <= 900] or unanswerable

    n_unans = min(len(unanswerable_short), max(1, num_shots // 3)) if unanswerable_short else 0
    n_ans = min(len(answerable_short), num_shots - n_unans)

    chosen = rng.sample(answerable_short, n_ans) + rng.sample(unanswerable_short, n_unans)
    rng.shuffle(chosen)
    return chosen


def build_user_prompt(
    context: str,
    question: str,
    few_shot_examples: list[dict[str, Any]] | None = None,
) -> str:
    parts: list[str] = []
    if few_shot_examples:
        parts.append("Dưới đây là một số ví dụ mẫu:\n")
        for idx, ex in enumerate(few_shot_examples, start=1):
            ans = ex["answers"]["text"][0] if ex["answers"]["text"] else NO_ANSWER_MARKER
            parts.append(
                f"Ví dụ {idx}:\n"
                f"Đoạn văn: {ex['context']}\n"
                f"Câu hỏi: {ex['question']}\n"
                f"Trả lời: {ans}\n"
            )
        parts.append("Bây giờ hãy trả lời câu hỏi sau:\n")

    parts.append(f"Đoạn văn: {context}\nCâu hỏi: {question}\nTrả lời:")
    return "\n".join(parts)


def parse_llm_answer(raw_text: str) -> str:
    """Clean model output and map no-answer markers to empty string for SQuAD 2.0."""
    text = (raw_text or "").strip()
    if not text:
        return ""
    # Take first non-empty line if the model produced extra lines
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    # Strip common prefixes or surrounding quotes
    first_line = re.sub(
        r"^(trả lời|câu trả lời|đáp án|answer)\s*[:\-]\s*",
        "",
        first_line,
        flags=re.IGNORECASE,
    ).strip()
    first_line = first_line.strip('"\'`“”')

    normalized = first_line.lower()
    no_ans_patterns = (
        NO_ANSWER_MARKER.lower(),
        "khong the tra loi",
        "không có câu trả lời",
        "không có thông tin",
        "không được đề cập",
        "unanswerable",
        "no answer",
    )
    for pat in no_ans_patterns:
        if pat in normalized:
            return ""
    return first_line


class BaseLLMRunner:
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise NotImplementedError

    def generate_batch(self, system_prompt: str, user_prompts: list[str]) -> list[str]:
        return [self.generate(system_prompt, p) for p in user_prompts]


class GeminiRunner(BaseLLMRunner):
    def __init__(self, model_name: str, temperature: float, max_tokens: int) -> None:
        from google import genai
        from google.genai import types

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY is not set. Add it to .env or environment.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model_name
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.models.generate_content(
            model=self.model_name,
            contents=user_prompt,
            config=self.config,
        )
        return resp.text or ""


class OpenAICompatibleRunner(BaseLLMRunner):
    def __init__(
        self,
        model_name: str,
        temperature: float,
        max_tokens: int,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        from openai import OpenAI

        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        resolved_url = base_url or os.getenv("OPENAI_BASE_URL") or None
        if not resolved_key:
            raise EnvironmentError("OPENAI_API_KEY is not set. Add it to .env or environment.")
        self.client = OpenAI(api_key=resolved_key, base_url=resolved_url)
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return resp.choices[0].message.content or ""


class HuggingFaceLocalRunner(BaseLLMRunner):
    def __init__(
        self,
        model_name: str,
        temperature: float,
        max_tokens: int,
        local_files_only: bool = False,
        max_input_length: int = 3072,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else (torch.float16 if torch.cuda.is_available() else torch.float32)
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            local_files_only=local_files_only,
        )
        self.model.eval()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_input_length = max_input_length
        self.torch = torch

    def _format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"{system_prompt}\n\n{user_prompt}\n"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_batch(system_prompt, [user_prompt])[0]

    def generate_batch(self, system_prompt: str, user_prompts: list[str]) -> list[str]:
        prompts = [self._format_prompt(system_prompt, p) for p in user_prompts]
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_input_length,
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[1]
        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        results: list[str] = []
        for row in outputs:
            gen_tokens = row[input_len:]
            results.append(self.tokenizer.decode(gen_tokens, skip_special_tokens=True))
        return results


def create_runner(args: argparse.Namespace) -> BaseLLMRunner:
    if args.provider == "gemini":
        return GeminiRunner(args.model_name, args.temperature, args.max_tokens)
    if args.provider == "openai_compatible":
        return OpenAICompatibleRunner(
            args.model_name,
            args.temperature,
            args.max_tokens,
            base_url=args.base_url,
            api_key=args.api_key,
        )
    if args.provider == "huggingface":
        return HuggingFaceLocalRunner(
            args.model_name,
            args.temperature,
            args.max_tokens,
            local_files_only=args.offline,
            max_input_length=args.max_input_length,
        )
    raise ValueError(f"Unknown provider: {args.provider}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-shot or few-shot LLM prompting on UIT-ViQuAD 2.0."
    )
    parser.add_argument(
        "--provider",
        type=str,
        required=True,
        choices=["gemini", "openai_compatible", "huggingface"],
        help="LLM backend provider.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Model ID (e.g. gemini-2.5-flash, gpt-4o-mini, Qwen/Qwen2.5-3B-Instruct).",
    )
    parser.add_argument(
        "--display-name",
        type=str,
        default=None,
        help="Readable model name for summary tables.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="zero-shot",
        choices=["zero-shot", "few-shot"],
        help="Prompting strategy.",
    )
    parser.add_argument("--num-shots", type=int, default=4, help="Number of few-shot demos.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--train-file", type=str, default=None)
    parser.add_argument("--eval-split", type=str, default="private_test", choices=["dev", "private_test"])
    parser.add_argument("--eval-file", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--base-url", type=str, default=None)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to wait between API calls.")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for local HuggingFace inference (e.g. 8-16 on T4, 32-64 on RTX 6000).")
    parser.add_argument("--max-input-length", type=int, default=3072, help="Max prompt token length for local HF models.")
    parser.add_argument("--offline", action="store_true", help="Force Hugging Face offline mode (local_files_only=True).")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subset limit for testing.")
    parser.add_argument("--save-every", type=int, default=20, help="Checkpoint predictions every N items.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if args.offline or Path(args.model_name).exists():
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    model_label = Path(args.model_name).name if Path(args.model_name).exists() else args.model_name
    safe_model_slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", model_label).strip("_")
    run_tag = f"{safe_model_slug}_{args.mode}"
    output_dir = args.output_dir or (Path("outputs") / "prompting" / run_tag)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_path = resolve_split_file(args.data_dir, args.eval_split, args.eval_file)
    eval_examples = load_squad_examples(eval_path)
    raw_eval_data = load_squad_raw(eval_path)
    if args.max_samples is not None:
        eval_examples = eval_examples[: args.max_samples]

    few_shot_demos: list[dict[str, Any]] = []
    if args.mode == "few-shot":
        train_path = resolve_split_file(args.data_dir, "train", args.train_file)
        train_examples = load_squad_examples(train_path)
        few_shot_demos = select_few_shot_examples(
            train_examples, num_shots=args.num_shots, seed=args.seed
        )
        (output_dir / "few_shot_demos.json").write_text(
            json.dumps(few_shot_demos, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    pred_file = output_dir / f"predictions_{args.eval_split}.json"
    predictions: dict[str, str] = {}
    if pred_file.exists():
        predictions = json.loads(pred_file.read_text(encoding="utf-8"))
        print(f"Resuming from existing predictions ({len(predictions)} completed): {pred_file}")

    runner = create_runner(args)
    pending = [ex for ex in eval_examples if ex["id"] not in predictions]
    print(
        f"=== Prompting {args.model_name} ({args.mode}) on {args.eval_split}: "
        f"{len(pending)} remaining / {len(eval_examples)} total ==="
    )

    batch_size = max(1, args.batch_size) if args.provider == "huggingface" else 1
    completed_since_save = 0

    for start in tqdm(range(0, len(pending), batch_size), desc=run_tag):
        chunk = pending[start : start + batch_size]
        prompts = [
            build_user_prompt(
                context=ex["context"],
                question=ex["question"],
                few_shot_examples=few_shot_demos if args.mode == "few-shot" else None,
            )
            for ex in chunk
        ]

        if batch_size > 1:
            raw_outputs = runner.generate_batch(SYSTEM_PROMPT, prompts)
            for ex, raw_out in zip(chunk, raw_outputs):
                predictions[ex["id"]] = parse_llm_answer(raw_out)
        else:
            ex = chunk[0]
            raw_out = ""
            for attempt in range(3):
                try:
                    raw_out = runner.generate(SYSTEM_PROMPT, prompts[0])
                    break
                except Exception as exc:
                    wait_sec = 2 ** (attempt + 1)
                    print(
                        f"[WARN] Error on {ex['id']} (attempt {attempt + 1}/3): {exc}. "
                        f"Retry in {wait_sec}s."
                    )
                    time.sleep(wait_sec)
            predictions[ex["id"]] = parse_llm_answer(raw_out)

        completed_since_save += len(chunk)
        if args.sleep > 0:
            time.sleep(args.sleep)
        if completed_since_save >= args.save_every:
            pred_file.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
            completed_since_save = 0

    pred_file.write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved predictions to: {pred_file}")

    display_name = args.display_name or f"{args.model_name} ({args.mode})"
    summary: dict[str, Any] = {
        "method": "Prompting",
        "model_key": run_tag,
        "display_name": display_name,
        "model_name_or_path": args.model_name,
        "provider": args.provider,
        "mode": args.mode,
        "num_shots": args.num_shots if args.mode == "few-shot" else 0,
        "splits": {},
    }

    if has_ground_truth_answers(raw_eval_data):
        eval_ids = set(predictions.keys())
        filtered_raw = []
        for art in raw_eval_data:
            new_paras = []
            for para in art.get("paragraphs", []):
                new_qas = [qa for qa in para.get("qas", []) if str(qa["id"]) in eval_ids]
                if new_qas:
                    new_paras.append({"context": para["context"], "qas": new_qas})
            if new_paras:
                filtered_raw.append({"title": art.get("title", ""), "paragraphs": new_paras})

        evaluator = _load_evaluator()
        metrics = evaluator.evaluate_predictions(dataset=filtered_raw, preds=predictions)
        eval_file = output_dir / f"eval_{args.eval_split}.json"
        eval_file.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["splits"][args.eval_split] = dict(metrics)
        print(f"\n[{args.eval_split}] Evaluation metrics:")
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    else:
        print(f"[{args.eval_split}] No ground-truth labels found; skipped automatic scoring.")

    summary_file = output_dir / "summary.json"
    summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved run summary to: {summary_file}")


if __name__ == "__main__":
    main()
