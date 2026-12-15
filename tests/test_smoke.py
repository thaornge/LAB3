"""Lightweight smoke tests verifying core Lab 3 pipeline logic without downloading models."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_utils import (
    load_squad_examples,
    prepare_train_features,
    prepare_validation_features,
)
from src.postprocess import postprocess_qa_predictions
from src.prompt_llm import build_user_prompt, parse_llm_answer, select_few_shot_examples
from src.summarize_results import build_rows, format_markdown_table


class DummySlowPhoBERTTokenizer:
    """Mimics PhoBERT slow BPE tokenizer behavior (@@ continuation, no fast offsets)."""

    is_fast = False
    pad_token_id = 1
    cls_token_id = 0
    bos_token_id = 0
    eos_token_id = 2
    unk_token = "<unk>"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}

    def tokenize(self, text: str) -> list[str]:
        import re

        tokens: list[str] = []
        for word in re.findall(r"\w+|[^\w\s]", text):
            if len(word) > 6:
                tokens.append(word[:3] + "@@")
                tokens.append(word[3:])
            else:
                tokens.append(word)
        return tokens

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        ids = []
        for tok in tokens:
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
            ids.append(self._vocab[tok])
        return ids

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 4 if pair else 2

    def build_inputs_with_special_tokens(self, q_ids: list[int], c_ids: list[int]) -> list[int]:
        return [0] + q_ids + [2, 2] + c_ids + [2]


def _load_evaluator():
    eval_path = PROJECT_ROOT / "scripts" / "evaluate-v2.0.py"
    spec = importlib.util.spec_from_file_location("squad_eval_v2", eval_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_end_to_end_smoke() -> None:
    context_text = (
        "Trường Đại học Công nghệ Thông tin trực thuộc Đại học Quốc gia TP.HCM "
        "được thành lập năm 2006."
    )
    ans_text = "năm 2006"
    sample_squad = {
        "version": "2.0",
        "data": [
            {
                "title": "UIT",
                "paragraphs": [
                    {
                        "context": context_text,
                        "qas": [
                            {
                                "id": "uit_001",
                                "question": "Trường được thành lập năm nào?",
                                "is_impossible": False,
                                "answers": [
                                    {
                                        "text": ans_text,
                                        "answer_start": context_text.index(ans_text),
                                    }
                                ],
                            },
                            {
                                "id": "uit_002",
                                "question": "Hiệu trưởng đầu tiên tên gì?",
                                "is_impossible": True,
                                "answers": [],
                            },
                        ],
                    }
                ],
            }
        ],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        data_file = tmp / "sample.json"
        data_file.write_text(json.dumps(sample_squad, ensure_ascii=False), encoding="utf-8")

        examples = load_squad_examples(data_file)
        assert len(examples) == 2
        assert examples[0]["answers"]["text"] == ["năm 2006"]
        assert examples[1]["is_impossible"] is True

        # Verify slow tokenizer (PhoBERT-style) feature preparation + offset alignment
        tok = DummySlowPhoBERTTokenizer()
        batch = {k: [ex[k] for ex in examples] for k in examples[0]}
        train_feats = prepare_train_features(batch, tok, max_length=64, doc_stride=16)
        assert len(train_feats["input_ids"]) == 2
        # Impossible question should map to CLS index 0
        assert train_feats["start_positions"][1] == 0
        assert train_feats["end_positions"][1] == 0

        val_feats = prepare_validation_features(batch, tok, max_length=64, doc_stride=16)
        val_list = [
            {k: val_feats[k][i] for k in val_feats} for i in range(len(val_feats["input_ids"]))
        ]

        # Construct synthetic perfect logits pointing to the exact gold span and CLS for impossible
        num_feats = len(val_list)
        seq_len = len(val_list[0]["input_ids"])
        start_logits = np.full((num_feats, seq_len), -5.0, dtype=np.float32)
        end_logits = np.full((num_feats, seq_len), -5.0, dtype=np.float32)

        start_logits[0, train_feats["start_positions"][0]] = 10.0
        end_logits[0, train_feats["end_positions"][0]] = 10.0
        start_logits[1, 0] = 10.0
        end_logits[1, 0] = 10.0

        preds, null_odds = postprocess_qa_predictions(
            examples=examples,
            features=val_list,
            raw_predictions=(start_logits, end_logits),
            cls_token_id=0,
            version_2_with_negative=True,
        )
        assert preds["uit_001"] == "năm 2006", f"Unexpected span: {preds['uit_001']!r}"
        assert preds["uit_002"] == "", f"Expected empty answer, got: {preds['uit_002']!r}"

        # Verify evaluate-v2.0.py scoring
        evaluator = _load_evaluator()
        metrics = evaluator.evaluate_predictions(
            dataset=sample_squad["data"], preds=preds, na_probs=null_odds
        )
        assert metrics["exact"] == 100.0
        assert metrics["f1"] == 100.0

        # Verify LLM prompting helpers
        demos = select_few_shot_examples(examples, num_shots=2, seed=42)
        prompt = build_user_prompt(examples[0]["context"], examples[0]["question"], demos)
        assert "Ví dụ 1:" in prompt
        assert parse_llm_answer("Trả lời: năm 2006") == "năm 2006"
        assert parse_llm_answer("KHÔNG THỂ TRẢ LỜI") == ""

        # Verify summary table builder
        rows = build_rows(
            [
                {
                    "method": "Fine-tuning",
                    "display_name": "mBERT",
                    "splits": {"private_test": metrics},
                }
            ],
            split="private_test",
        )
        md = format_markdown_table(rows)
        assert "| Fine-tuning | mBERT | 100.00 | 100.00 |" in md

    print("ALL SMOKE TESTS PASSED!")


if __name__ == "__main__":
    test_end_to_end_smoke()
