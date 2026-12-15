"""Dataset loading and tokenization utilities for UIT-ViQuAD 2.0 (SQuAD 2.0 format).

Supports both fast Hugging Face tokenizers (mBERT, XLM-R, ViCLSR) and slow
tokenizers without Rust offset mappings (PhoBERT).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def resolve_split_file(data_dir: str | Path, split: str, explicit_path: str | None = None) -> Path:
    """Resolve a dataset split JSON path by explicit path or fuzzy match in data_dir."""
    if explicit_path:
        path = Path(explicit_path)
        if not path.exists():
            raise FileNotFoundError(f"Split file not found: {path}")
        return path

    base = Path(data_dir)
    if not base.exists():
        raise FileNotFoundError(f"Data directory not found: {base}")

    candidates = [
        base / f"{split}.json",
        *sorted(base.rglob(f"*{split}*.json")),
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand

    raise FileNotFoundError(
        f"Could not find a JSON file for split '{split}' under '{base}'. "
        "Run `python scripts/download_data.py` or pass the file path explicitly."
    )


def load_squad_raw(json_path: str | Path) -> list[dict[str, Any]]:
    """Return the raw SQuAD `data` list from a UIT-ViQuAD 2.0 JSON file."""
    with Path(json_path).open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "data" in obj:
        return obj["data"]
    if isinstance(obj, list):
        return obj
    raise ValueError(f"Unsupported SQuAD JSON format in {json_path}")


def has_ground_truth_answers(raw_data: list[dict[str, Any]]) -> bool:
    """Return True if the split contains ground-truth answers or is_impossible annotations."""
    for article in raw_data:
        for para in article.get("paragraphs", []):
            for qa in para.get("qas", []):
                if "answers" in qa or "is_impossible" in qa:
                    return True
    return False


def load_squad_examples(json_path: str | Path) -> list[dict[str, Any]]:
    """Flatten a SQuAD 2.0 / UIT-ViQuAD 2.0 JSON file into QA example dictionaries."""
    raw_data = load_squad_raw(json_path)
    examples: list[dict[str, Any]] = []

    for article in raw_data:
        title = article.get("title", "")
        for para in article.get("paragraphs", []):
            context = para["context"]
            for qa in para.get("qas", []):
                raw_answers = qa.get("answers", []) or []
                texts = [a["text"] for a in raw_answers if "text" in a]
                starts = [int(a["answer_start"]) for a in raw_answers if "answer_start" in a]
                is_impossible = bool(qa.get("is_impossible", len(texts) == 0))
                examples.append(
                    {
                        "id": str(qa["id"]),
                        "title": title,
                        "context": context,
                        "question": qa["question"],
                        "answers": {
                            "text": texts,
                            "answer_start": starts,
                        },
                        "is_impossible": is_impossible,
                    }
                )
    return examples


def _compute_slow_offsets(text: str, tokens: list[str], unk_token: str | None = None) -> list[tuple[int, int]]:
    """Align slow-tokenizer tokens (e.g. PhoBERT BPE with `@@`) back to character spans."""
    offsets: list[tuple[int, int]] = []
    cursor = 0
    text_len = len(text)
    lower_text = text.lower()
    prev_continues = False

    for tok in tokens:
        if tok == unk_token:
            while cursor < text_len and text[cursor].isspace():
                cursor += 1
            start = cursor
            while cursor < text_len and not text[cursor].isspace():
                cursor += 1
            offsets.append((start, cursor))
            prev_continues = False
            continue

        continues_next = tok.endswith("@@")
        clean = tok[:-2] if continues_next else tok
        if clean.startswith("##"):
            clean = clean[2:]
            prev_continues = True
        elif clean.startswith("▁"):
            clean = clean[1:]
            prev_continues = False

        if not clean:
            offsets.append((cursor, cursor))
            prev_continues = continues_next
            continue

        if not prev_continues:
            while cursor < text_len and text[cursor].isspace():
                cursor += 1

        # Exact match first, then case-insensitive match within a small window
        idx = text.find(clean, cursor, min(text_len, cursor + max(32, len(clean) * 4)))
        if idx == -1:
            idx = lower_text.find(clean.lower(), cursor, min(text_len, cursor + max(32, len(clean) * 4)))
        if idx == -1:
            # Handle underscore-joined words if tokenizer introduced underscores
            spaced = clean.replace("_", " ")
            idx = text.find(spaced, cursor, min(text_len, cursor + max(32, len(spaced) * 4)))
            if idx != -1:
                clean = spaced

        if idx != -1:
            start = idx
            end = idx + len(clean)
            cursor = end
        else:
            start = cursor
            end = min(text_len, cursor + len(clean))
            cursor = end

        offsets.append((start, end))
        prev_continues = continues_next

    return offsets


def _prepare_slow_features(
    examples: dict[str, list[Any]],
    tokenizer: Any,
    max_length: int,
    doc_stride: int,
    is_training: bool,
) -> dict[str, list[Any]]:
    """Build sliding-window QA features for slow tokenizers such as PhoBERT."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    unk_token = getattr(tokenizer, "unk_token", None)

    num_special = tokenizer.num_special_tokens_to_add(pair=True)
    # Build a tiny dummy pair to discover where question and context land
    dummy = tokenizer.build_inputs_with_special_tokens([11], [22])
    q_offset = dummy.index(11)
    c_offset_after_q = dummy.index(22) - q_offset - 1  # number of separator tokens between q and c

    out: dict[str, list[Any]] = {
        "input_ids": [],
        "attention_mask": [],
    }
    if is_training:
        out["start_positions"] = []
        out["end_positions"] = []
    else:
        out["example_id"] = []
        out["offset_mapping"] = []

    num_examples = len(examples["id"])
    for i in range(num_examples):
        question = examples["question"][i].strip()
        context = examples["context"][i]
        answers = examples["answers"][i]

        q_tokens = tokenizer.tokenize(question)
        q_ids = tokenizer.convert_tokens_to_ids(q_tokens)

        max_q_len = max(16, min(len(q_ids), max_length // 3))
        if len(q_ids) > max_q_len:
            q_ids = q_ids[:max_q_len]

        max_c_len = max_length - len(q_ids) - num_special
        if max_c_len <= 0:
            raise ValueError(
                f"max_length={max_length} is too small for question length {len(q_ids)}."
            )

        c_tokens = tokenizer.tokenize(context)
        c_ids = tokenizer.convert_tokens_to_ids(c_tokens)
        c_offsets = _compute_slow_offsets(context, c_tokens, unk_token=unk_token)

        stride_step = max(1, max_c_len - doc_stride)
        chunk_starts = list(range(0, max(1, len(c_ids)), stride_step))

        for start_tok in chunk_starts:
            end_tok = min(len(c_ids), start_tok + max_c_len)
            chunk_ids = c_ids[start_tok:end_tok]
            chunk_offsets = c_offsets[start_tok:end_tok]

            input_ids = tokenizer.build_inputs_with_special_tokens(q_ids, chunk_ids)
            attn_mask = [1] * len(input_ids)

            c_start_idx = q_offset + len(q_ids) + c_offset_after_q
            c_end_idx = c_start_idx + len(chunk_ids) - 1

            pad_len = max_length - len(input_ids)
            if pad_len > 0:
                input_ids = input_ids + [pad_id] * pad_len
                attn_mask = attn_mask + [0] * pad_len

            cls_index = input_ids.index(cls_id) if cls_id in input_ids else 0

            out["input_ids"].append(input_ids)
            out["attention_mask"].append(attn_mask)

            if is_training:
                if len(answers["answer_start"]) == 0:
                    out["start_positions"].append(cls_index)
                    out["end_positions"].append(cls_index)
                else:
                    start_char = answers["answer_start"][0]
                    end_char = start_char + len(answers["text"][0])

                    if not chunk_offsets or not (
                        chunk_offsets[0][0] <= start_char and chunk_offsets[-1][1] >= end_char
                    ):
                        out["start_positions"].append(cls_index)
                        out["end_positions"].append(cls_index)
                    else:
                        tok_start = 0
                        while tok_start < len(chunk_offsets) and chunk_offsets[tok_start][0] <= start_char:
                            tok_start += 1
                        tok_start = max(0, tok_start - 1)

                        tok_end = len(chunk_offsets) - 1
                        while tok_end >= 0 and chunk_offsets[tok_end][1] >= end_char:
                            tok_end -= 1
                        tok_end = min(len(chunk_offsets) - 1, tok_end + 1)

                        if tok_start > tok_end:
                            out["start_positions"].append(cls_index)
                            out["end_positions"].append(cls_index)
                        else:
                            out["start_positions"].append(c_start_idx + tok_start)
                            out["end_positions"].append(c_start_idx + tok_end)
            else:
                offset_map: list[tuple[int, int] | None] = [None] * max_length
                for rel_idx, span in enumerate(chunk_offsets):
                    offset_map[c_start_idx + rel_idx] = span
                out["example_id"].append(examples["id"][i])
                out["offset_mapping"].append(offset_map)

            if end_tok == len(c_ids):
                break

    return out


def prepare_train_features(
    examples: dict[str, list[Any]],
    tokenizer: Any,
    max_length: int = 384,
    doc_stride: int = 128,
) -> dict[str, list[Any]]:
    """Tokenize training examples with SQuAD 2.0 start/end label alignment."""
    if not getattr(tokenizer, "is_fast", False):
        return _prepare_slow_features(
            examples=examples,
            tokenizer=tokenizer,
            max_length=max_length,
            doc_stride=doc_stride,
            is_training=True,
        )

    pad_on_right = tokenizer.padding_side == "right"
    questions = [q.lstrip() for q in examples["question"]]
    tokenized = tokenizer(
        questions if pad_on_right else examples["context"],
        examples["context"] if pad_on_right else questions,
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    tokenized["start_positions"] = []
    tokenized["end_positions"] = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i]
        cls_index = (
            input_ids.index(tokenizer.cls_token_id)
            if tokenizer.cls_token_id in input_ids
            else 0
        )
        sequence_ids = tokenized.sequence_ids(i)
        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]

        if len(answers["answer_start"]) == 0:
            tokenized["start_positions"].append(cls_index)
            tokenized["end_positions"].append(cls_index)
            continue

        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])
        context_seq_id = 1 if pad_on_right else 0

        token_start_index = 0
        while token_start_index < len(sequence_ids) and sequence_ids[token_start_index] != context_seq_id:
            token_start_index += 1

        token_end_index = len(input_ids) - 1
        while token_end_index >= 0 and sequence_ids[token_end_index] != context_seq_id:
            token_end_index -= 1

        if token_start_index > token_end_index or not (
            offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char
        ):
            tokenized["start_positions"].append(cls_index)
            tokenized["end_positions"].append(cls_index)
        else:
            while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
                token_start_index += 1
            tokenized["start_positions"].append(token_start_index - 1)

            while token_end_index >= 0 and offsets[token_end_index][1] >= end_char:
                token_end_index -= 1
            tokenized["end_positions"].append(token_end_index + 1)

    return tokenized


def prepare_validation_features(
    examples: dict[str, list[Any]],
    tokenizer: Any,
    max_length: int = 384,
    doc_stride: int = 128,
) -> dict[str, list[Any]]:
    """Tokenize validation/test examples keeping example_id and context offset_mapping."""
    if not getattr(tokenizer, "is_fast", False):
        return _prepare_slow_features(
            examples=examples,
            tokenizer=tokenizer,
            max_length=max_length,
            doc_stride=doc_stride,
            is_training=False,
        )

    pad_on_right = tokenizer.padding_side == "right"
    questions = [q.lstrip() for q in examples["question"]]
    tokenized = tokenizer(
        questions if pad_on_right else examples["context"],
        examples["context"] if pad_on_right else questions,
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    tokenized["example_id"] = []
    context_seq_id = 1 if pad_on_right else 0

    for i in range(len(tokenized["input_ids"])):
        sequence_ids = tokenized.sequence_ids(i)
        sample_index = sample_mapping[i]
        tokenized["example_id"].append(examples["id"][sample_index])
        tokenized["offset_mapping"][i] = [
            o if sequence_ids[k] == context_seq_id else None
            for k, o in enumerate(tokenized["offset_mapping"][i])
        ]

    return tokenized
