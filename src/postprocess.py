"""SQuAD 2.0 / UIT-ViQuAD 2.0 post-processing from start/end logits to answer spans."""

from __future__ import annotations

import collections
from typing import Any

import numpy as np


def postprocess_qa_predictions(
    examples: list[dict[str, Any]],
    features: Any,
    raw_predictions: tuple[np.ndarray, np.ndarray],
    cls_token_id: int | None = None,
    version_2_with_negative: bool = True,
    n_best_size: int = 20,
    max_answer_length: int = 50,
    null_score_diff_threshold: float = 0.0,
) -> tuple[dict[str, str], dict[str, float]]:
    """Convert raw model start/end logits into predictions and no-answer odds."""
    all_start_logits, all_end_logits = raw_predictions
    if len(all_start_logits) != len(features):
        raise ValueError(
            f"Got {len(all_start_logits)} predictions for {len(features)} features."
        )

    example_id_to_index = {ex["id"]: i for i, ex in enumerate(examples)}
    features_per_example: dict[int, list[int]] = collections.defaultdict(list)
    for feat_idx in range(len(features)):
        ex_id = features[feat_idx]["example_id"]
        features_per_example[example_id_to_index[ex_id]].append(feat_idx)

    all_predictions: dict[str, str] = collections.OrderedDict()
    all_null_odds: dict[str, float] = collections.OrderedDict()

    for ex_idx, example in enumerate(examples):
        feature_indices = features_per_example[ex_idx]
        context = example["context"]
        min_null_score: float | None = None
        prelim_predictions: list[dict[str, Any]] = []

        for feat_idx in feature_indices:
            start_logits = all_start_logits[feat_idx]
            end_logits = all_end_logits[feat_idx]
            offset_mapping = features[feat_idx]["offset_mapping"]
            input_ids = features[feat_idx]["input_ids"]

            if cls_token_id is not None and cls_token_id in input_ids:
                cls_index = list(input_ids).index(cls_token_id)
            else:
                cls_index = 0

            feature_null_score = float(start_logits[cls_index] + end_logits[cls_index])
            if min_null_score is None or feature_null_score < min_null_score:
                min_null_score = feature_null_score

            start_indexes = np.argsort(start_logits)[-1 : -n_best_size - 1 : -1].tolist()
            end_indexes = np.argsort(end_logits)[-1 : -n_best_size - 1 : -1].tolist()

            for start_index in start_indexes:
                for end_index in end_indexes:
                    if (
                        start_index >= len(offset_mapping)
                        or end_index >= len(offset_mapping)
                        or offset_mapping[start_index] is None
                        or offset_mapping[end_index] is None
                    ):
                        continue
                    if end_index < start_index or (end_index - start_index + 1) > max_answer_length:
                        continue

                    start_char = offset_mapping[start_index][0]
                    end_char = offset_mapping[end_index][1]
                    prelim_predictions.append(
                        {
                            "offsets": (start_char, end_char),
                            "score": float(start_logits[start_index] + end_logits[end_index]),
                            "start_logit": float(start_logits[start_index]),
                            "end_logit": float(end_logits[end_index]),
                        }
                    )

        if version_2_with_negative and min_null_score is not None:
            prelim_predictions.append(
                {
                    "offsets": (0, 0),
                    "score": min_null_score,
                    "start_logit": 0.0,
                    "end_logit": 0.0,
                    "is_empty": True,
                }
            )

        predictions = sorted(prelim_predictions, key=lambda x: x["score"], reverse=True)[:n_best_size]

        # Extract span texts
        for pred in predictions:
            if pred.get("is_empty"):
                pred["text"] = ""
            else:
                start_char, end_char = pred["offsets"]
                pred["text"] = context[start_char:end_char].strip()

        # Find best non-empty prediction
        best_non_null = next((p for p in predictions if p["text"] != ""), None)

        if not version_2_with_negative:
            all_predictions[example["id"]] = best_non_null["text"] if best_non_null else ""
            all_null_odds[example["id"]] = 0.0
        else:
            if best_non_null is None:
                all_predictions[example["id"]] = ""
                all_null_odds[example["id"]] = 1e6
            else:
                null_score = min_null_score if min_null_score is not None else 0.0
                score_diff = float(null_score - best_non_null["score"])
                all_null_odds[example["id"]] = score_diff
                if score_diff > null_score_diff_threshold:
                    all_predictions[example["id"]] = ""
                else:
                    all_predictions[example["id"]] = best_non_null["text"]

    return all_predictions, all_null_odds
