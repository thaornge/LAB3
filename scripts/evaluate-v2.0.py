"""Official evaluation script for SQuAD version 2.0 (UTF-8 safe for UIT-ViQuAD 2.0).

Adapted from: https://rajpurkar.github.io/SQuAD-explorer/
Computes Exact Match (EM) and F1-score for answerable (HasAns),
unanswerable (NoAns), and overall questions, with optional no-answer
probability threshold search.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import string
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        "Official evaluation script for SQuAD version 2.0 / UIT-ViQuAD 2.0."
    )
    parser.add_argument("data_file", metavar="data.json", help="Input data JSON file.")
    parser.add_argument("pred_file", metavar="pred.json", help="Model predictions JSON file.")
    parser.add_argument(
        "--out-file",
        "-o",
        metavar="eval.json",
        help="Write accuracy metrics to file (default is stdout).",
    )
    parser.add_argument(
        "--na-prob-file",
        "-n",
        metavar="na_prob.json",
        help="Model estimates of probability of no answer.",
    )
    parser.add_argument(
        "--na-prob-thresh",
        "-t",
        type=float,
        default=1.0,
        help='Predict "" if no-answer probability exceeds this (default = 1.0).',
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    return parser.parse_args()


def make_qid_to_has_ans(dataset: list[dict]) -> dict[str, bool]:
    qid_to_has_ans: dict[str, bool] = {}
    for article in dataset:
        for p in article["paragraphs"]:
            for qa in p["qas"]:
                qid_to_has_ans[str(qa["id"])] = bool(qa.get("answers"))
    return qid_to_has_ans


def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, English articles, and extra whitespace."""

    def remove_articles(text: str) -> str:
        regex = re.compile(r"\b(a|an|the)\b", re.UNICODE)
        return re.sub(regex, " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def get_tokens(s: str) -> list[str]:
    if not s:
        return []
    return normalize_answer(s).split()


def compute_exact(a_gold: str, a_pred: str) -> int:
    return int(normalize_answer(a_gold) == normalize_answer(a_pred))


def compute_f1(a_gold: str, a_pred: str) -> float:
    gold_toks = get_tokens(a_gold)
    pred_toks = get_tokens(a_pred)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        return float(int(gold_toks == pred_toks))
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_toks)
    recall = 1.0 * num_same / len(gold_toks)
    return (2 * precision * recall) / (precision + recall)


def get_raw_scores(
    dataset: list[dict], preds: dict[str, str]
) -> tuple[dict[str, float], dict[str, float]]:
    exact_scores: dict[str, float] = {}
    f1_scores: dict[str, float] = {}
    for article in dataset:
        for p in article["paragraphs"]:
            for qa in p["qas"]:
                qid = str(qa["id"])
                gold_answers = [
                    a["text"] for a in qa.get("answers", []) if normalize_answer(a["text"])
                ]
                if not gold_answers:
                    gold_answers = [""]
                if qid not in preds:
                    print(f"Missing prediction for {qid}", file=sys.stderr)
                    continue
                a_pred = preds[qid] or ""
                exact_scores[qid] = float(max(compute_exact(a, a_pred) for a in gold_answers))
                f1_scores[qid] = float(max(compute_f1(a, a_pred) for a in gold_answers))
    return exact_scores, f1_scores


def apply_no_ans_threshold(
    scores: dict[str, float],
    na_probs: dict[str, float],
    qid_to_has_ans: dict[str, bool],
    na_prob_thresh: float,
) -> dict[str, float]:
    new_scores: dict[str, float] = {}
    for qid, s in scores.items():
        pred_na = na_probs.get(qid, 0.0) > na_prob_thresh
        if pred_na:
            new_scores[qid] = float(not qid_to_has_ans[qid])
        else:
            new_scores[qid] = s
    return new_scores


def make_eval_dict(
    exact_scores: dict[str, float],
    f1_scores: dict[str, float],
    qid_list: list[str] | None = None,
) -> collections.OrderedDict:
    if qid_list is None:
        total = len(exact_scores)
        return collections.OrderedDict(
            [
                ("exact", 100.0 * sum(exact_scores.values()) / total if total else 0.0),
                ("f1", 100.0 * sum(f1_scores.values()) / total if total else 0.0),
                ("total", total),
            ]
        )
    total = len(qid_list)
    return collections.OrderedDict(
        [
            ("exact", 100.0 * sum(exact_scores.get(k, 0.0) for k in qid_list) / total if total else 0.0),
            ("f1", 100.0 * sum(f1_scores.get(k, 0.0) for k in qid_list) / total if total else 0.0),
            ("total", total),
        ]
    )


def merge_eval(main_eval: dict, new_eval: dict, prefix: str) -> None:
    for k in new_eval:
        main_eval[f"{prefix}_{k}"] = new_eval[k]


def find_best_thresh(
    preds: dict[str, str],
    scores: dict[str, float],
    na_probs: dict[str, float],
    qid_to_has_ans: dict[str, bool],
) -> tuple[float, float]:
    num_no_ans = sum(1 for k in qid_to_has_ans if not qid_to_has_ans[k])
    cur_score = float(num_no_ans)
    best_score = cur_score
    best_thresh = 0.0
    qid_list = sorted(na_probs, key=lambda k: na_probs[k])
    for qid in qid_list:
        if qid not in scores:
            continue
        if qid_to_has_ans[qid]:
            diff = scores[qid]
        else:
            if preds.get(qid):
                diff = -1.0
            else:
                diff = 0.0
        cur_score += diff
        if cur_score > best_score:
            best_score = cur_score
            best_thresh = na_probs[qid]
    total = len(scores)
    return (100.0 * best_score / total if total else 0.0), best_thresh


def find_all_best_thresh(
    main_eval: dict,
    preds: dict[str, str],
    exact_raw: dict[str, float],
    f1_raw: dict[str, float],
    na_probs: dict[str, float],
    qid_to_has_ans: dict[str, bool],
) -> None:
    best_exact, exact_thresh = find_best_thresh(preds, exact_raw, na_probs, qid_to_has_ans)
    best_f1, f1_thresh = find_best_thresh(preds, f1_raw, na_probs, qid_to_has_ans)
    main_eval["best_exact"] = best_exact
    main_eval["best_exact_thresh"] = exact_thresh
    main_eval["best_f1"] = best_f1
    main_eval["best_f1_thresh"] = f1_thresh


def evaluate_predictions(
    dataset: list[dict],
    preds: dict[str, str],
    na_probs: dict[str, float] | None = None,
    na_prob_thresh: float = 1.0,
) -> collections.OrderedDict:
    preds_str = {str(k): (v if v is not None else "") for k, v in preds.items()}
    qid_to_has_ans = make_qid_to_has_ans(dataset)
    has_ans_qids = [k for k, v in qid_to_has_ans.items() if v]
    no_ans_qids = [k for k, v in qid_to_has_ans.items() if not v]

    if na_probs is None:
        na_probs_str = {k: 0.0 for k in qid_to_has_ans}
    else:
        na_probs_str = {str(k): float(v) for k, v in na_probs.items()}
        for k in qid_to_has_ans:
            na_probs_str.setdefault(k, 0.0)

    exact_raw, f1_raw = get_raw_scores(dataset, preds_str)
    exact_thresh = apply_no_ans_threshold(exact_raw, na_probs_str, qid_to_has_ans, na_prob_thresh)
    f1_thresh = apply_no_ans_threshold(f1_raw, na_probs_str, qid_to_has_ans, na_prob_thresh)

    out_eval = make_eval_dict(exact_thresh, f1_thresh)
    if has_ans_qids:
        has_ans_eval = make_eval_dict(exact_thresh, f1_thresh, qid_list=has_ans_qids)
        merge_eval(out_eval, has_ans_eval, "HasAns")
    if no_ans_qids:
        no_ans_eval = make_eval_dict(exact_thresh, f1_thresh, qid_list=no_ans_qids)
        merge_eval(out_eval, no_ans_eval, "NoAns")

    if na_probs is not None:
        find_all_best_thresh(out_eval, preds_str, exact_raw, f1_raw, na_probs_str, qid_to_has_ans)

    return out_eval


def main() -> None:
    opts = parse_args()
    with open(opts.data_file, "r", encoding="utf-8") as f:
        dataset_json = json.load(f)
        dataset = dataset_json["data"]
    with open(opts.pred_file, "r", encoding="utf-8") as f:
        preds = json.load(f)

    na_probs = None
    if opts.na_prob_file:
        with open(opts.na_prob_file, "r", encoding="utf-8") as f:
            na_probs = json.load(f)

    out_eval = evaluate_predictions(
        dataset=dataset,
        preds=preds,
        na_probs=na_probs,
        na_prob_thresh=opts.na_prob_thresh,
    )

    if opts.out_file:
        with open(opts.out_file, "w", encoding="utf-8") as f:
            json.dump(out_eval, f, ensure_ascii=False, indent=2)
    else:
        print(json.dumps(out_eval, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
