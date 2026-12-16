"""SQuAD 2.0 / UIT-ViQuAD 2.0 evaluation (EM and F1)."""

from __future__ import annotations

import argparse
import collections
import json
import string
import sys


def normalize_answer(s: str) -> str:
    """Lowercase, strip punctuation, and normalize whitespace (Vietnamese-safe; no article removal)."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def compute_exact(gold: str, pred: str) -> float:
    return float(normalize_answer(gold) == normalize_answer(pred))


def compute_f1(gold: str, pred: str) -> float:
    g_toks = normalize_answer(gold).split()
    p_toks = normalize_answer(pred).split()
    if not g_toks or not p_toks:
        return float(g_toks == p_toks)
    common = sum((collections.Counter(g_toks) & collections.Counter(p_toks)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p_toks), common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def _iter_gold_qas(dataset: list[dict]):
    """Yield (qid, gold_texts, has_answer) from either nested SQuAD or flat HF JSON."""
    if not dataset:
        return
    if "paragraphs" in dataset[0]:
        for art in dataset:
            for para in art.get("paragraphs", []):
                for qa in para.get("qas", []):
                    ans = qa.get("answers") or []
                    texts = [a["text"] for a in ans if a.get("text") is not None]
                    yield str(qa["id"]), texts, bool(texts)
    else:
        for row in dataset:
            ans = row.get("answers") or {}
            if isinstance(ans, dict):
                texts = [t for t in (ans.get("text") or []) if t is not None]
            else:
                texts = [a["text"] for a in ans if a.get("text") is not None]
            yield str(row["id"]), texts, bool(texts)


def _find_best_thresh(
    preds: dict[str, str],
    scores: dict[str, float],
    na_probs: dict[str, float],
    has_ans: dict[str, bool],
) -> tuple[float, float]:
    cur = float(sum(1 for v in has_ans.values() if not v))
    best, best_t = cur, 0.0
    for qid in sorted(na_probs, key=lambda k: na_probs[k]):
        if qid not in scores:
            continue
        cur += scores[qid] if has_ans[qid] else (-1.0 if preds.get(qid) else 0.0)
        if cur > best:
            best, best_t = cur, na_probs[qid]
    total = len(scores)
    return (100.0 * best / total if total else 0.0), best_t


def evaluate_predictions(
    dataset: list[dict],
    preds: dict[str, str],
    na_probs: dict[str, float] | None = None,
    na_prob_thresh: float = 1.0,
) -> dict[str, float | int]:
    preds_s = {str(k): (v or "") for k, v in preds.items()}
    has_ans: dict[str, bool] = {}
    exact_raw: dict[str, float] = {}
    f1_raw: dict[str, float] = {}

    for qid, raw_texts, is_has_ans in _iter_gold_qas(dataset):
        golds = [t for t in raw_texts if normalize_answer(t)] or [""]
        has_ans[qid] = is_has_ans
        if qid not in preds_s:
            continue
        pred = preds_s[qid]
        exact_raw[qid] = max(compute_exact(g, pred) for g in golds)
        f1_raw[qid] = max(compute_f1(g, pred) for g in golds)

    probs = {qid: float(na_probs.get(qid, 0.0)) for qid in has_ans} if na_probs else {qid: 0.0 for qid in has_ans}
    exact_t = {q: (float(not has_ans[q]) if probs[q] > na_prob_thresh else s) for q, s in exact_raw.items()}
    f1_t = {q: (float(not has_ans[q]) if probs[q] > na_prob_thresh else s) for q, s in f1_raw.items()}

    def _agg(qids: list[str]) -> tuple[float, float, int]:
        n = len(qids)
        if n == 0:
            return 0.0, 0.0, 0
        return 100.0 * sum(exact_t.get(q, 0.0) for q in qids) / n, 100.0 * sum(f1_t.get(q, 0.0) for q in qids) / n, n

    all_qids = list(exact_t.keys())
    has_qids = [q for q, v in has_ans.items() if v and q in exact_t]
    no_qids = [q for q, v in has_ans.items() if not v and q in exact_t]

    em, f1, total = _agg(all_qids)
    out: dict[str, float | int] = {"exact": em, "f1": f1, "total": total}
    if has_qids:
        out["HasAns_exact"], out["HasAns_f1"], out["HasAns_total"] = _agg(has_qids)
    if no_qids:
        out["NoAns_exact"], out["NoAns_f1"], out["NoAns_total"] = _agg(no_qids)
    if na_probs is not None:
        out["best_exact"], out["best_exact_thresh"] = _find_best_thresh(preds_s, exact_raw, probs, has_ans)
        out["best_f1"], out["best_f1_thresh"] = _find_best_thresh(preds_s, f1_raw, probs, has_ans)
    return out


def main() -> None:
    p = argparse.ArgumentParser("SQuAD 2.0 / UIT-ViQuAD 2.0 evaluator")
    p.add_argument("data_file")
    p.add_argument("pred_file")
    p.add_argument("--na-prob-file", "-n", default=None)
    p.add_argument("--na-prob-thresh", "-t", type=float, default=1.0)
    p.add_argument("--out-file", "-o", default=None)
    if len(sys.argv) == 1:
        p.print_help()
        sys.exit(1)
    args = p.parse_args()

    raw = json.load(open(args.data_file, encoding="utf-8"))
    dataset = raw["data"] if isinstance(raw, dict) and "data" in raw else raw
    preds = json.load(open(args.pred_file, encoding="utf-8"))
    na_probs = json.load(open(args.na_prob_file, encoding="utf-8")) if args.na_prob_file else None
    res = evaluate_predictions(dataset, preds, na_probs, args.na_prob_thresh)

    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out_file:
        open(args.out_file, "w", encoding="utf-8").write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
